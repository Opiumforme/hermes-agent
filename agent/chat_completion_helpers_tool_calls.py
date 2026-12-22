"""Streamed tool-call delta assembly for the chat-completions stream (and Relay's accumulator)."""

from typing import Optional

from agent.reasoning_carriers import field

_JSON_WS = " \t\r\n"
_JSON_ESCAPES = ('"', "\\", "/", "b", "f", "n", "r", "t", "u")
_HEX_DIGITS = "0123456789abcdefABCDEF"


def _step_json_string(ch: str, escaped: bool, u_rem: int) -> tuple[bool, bool, bool, int]:
    """Advance JSON string state by one character; returns ``(valid, in_string, escaped, u_rem)``."""
    if u_rem:
        return (ch in _HEX_DIGITS), True, False, (u_rem - 1 if ch in _HEX_DIGITS else 0)
    if escaped:
        return (ch in _JSON_ESCAPES), True, False, (4 if ch == "u" else 0)
    if ch == "\\":
        return True, True, True, 0
    if ch == '"':
        return True, False, False, 0
    return (ord(ch) >= 0x20), True, False, 0


def _json_token_allowed(ch: str, last_sig: str, stack: list[str], started: bool) -> bool:
    """Whether non-whitespace JSON token ``ch`` outside a string can legally follow ``last_sig``."""
    if started and not stack:
        return False
    if last_sig == '"' and ch not in (":", ",", "}", "]"):
        return False
    if last_sig == "{" and ch not in ('"', "}"):
        return False
    if last_sig in ("}", "]") and ch not in (",", "}", "]"):
        return False
    if last_sig == "," and stack and stack[-1] == "{" and ch not in ('"', "}"):
        return False
    if ch in ("{", "[") and started:
        return last_sig in (":", "[") or (last_sig == "," and bool(stack) and stack[-1] == "[")
    return True


def _scan_json_state(
    text: str,
    containers: list[str],
    in_string: bool = False,
    escaped: bool = False,
    u_rem: int = 0,
    started: bool = False,
    last_sig: str = "",
) -> tuple[bool, bool, int, bool, str]:
    """Scan ``text`` for structural JSON container/string state (mutates ``containers`` in O(1)/char)."""
    for ch in text:
        if in_string:
            _, in_string, escaped, u_rem = _step_json_string(ch, escaped, u_rem)
            if not in_string:
                last_sig = '"'
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            containers.append(ch)
            started = True
            last_sig = ch
        elif ch in "}]":
            if containers:
                containers.pop()
            last_sig = ch
        elif ch not in _JSON_WS:
            last_sig = ch
    return in_string, escaped, u_rem, started, last_sig


class _ToolCallAccumulator:
    """Assemble streamed tool-call deltas into complete ``tool_calls`` entries
    (``acc``: slot index -> entry dict). Ollama-compatible endpoints reuse index 0
    for every call in a parallel batch, distinguishing them only by id, so a new
    id at an already-seen raw index is redirected to a fresh slot."""

    def __init__(self):
        self.acc: dict = {}
        self._notified: set = set()
        self._active_slot_by_idx: dict = {}  # raw_index -> current slot in acc
        self._slots_by_id: dict[str, set[int]] = {}  # non-empty id -> slots carrying it
        # Argument deltas are collected per slot and joined once in ``materialize`` —
        # ``+=`` per chunk rebuilds the whole string every delta (quadratic on big args).
        self._argument_parts: dict[int, list[str]] = {}
        # slot -> (parts scanned, containers, in_string, escaped, u_rem, started, last_sig); see ``_scan_arguments``.
        self._arg_scan: dict[int, tuple[int, list[str], bool, bool, int, bool, str]] = {}

    def materialize(self) -> dict:
        """Join buffered argument deltas into each entry's ``arguments``; idempotent. Returns ``acc``."""
        for idx, parts in self._argument_parts.items():
            self.acc[idx]["function"]["arguments"] = "".join(parts)
        return self.acc

    def _starts_new_call(self, tc_delta, slot: int) -> bool:
        """Whether a fresh id at a reused raw index opens a new call (Ollama parallel batch) or
        continues the current one. LM Studio and Kimi send a fresh id on every argument fragment
        with no name, and some MiniMax routes resend the same name on each fragment too: only a
        named delta can start a call, and a same-name one only once the current call's arguments
        have closed (two parallel calls of one tool must still split)."""
        name = getattr(getattr(tc_delta, "function", None), "name", None)
        if not name:
            return False
        if name != self.acc.get(slot, {}).get("function", {}).get("name"):
            return True
        return self._arguments_closed(slot)

    def _scan_arguments(self, slot: int) -> tuple[list[str], bool, bool, int, bool, str]:
        """Incrementally scan argument fragments for structural balance (linear per call)."""
        parts = self._argument_parts.get(slot, [])
        state = self._arg_scan.get(slot)
        if state is None:
            done, containers, in_string, escaped, u_rem, started, last_sig = 0, [], False, False, 0, False, ""
        else:
            done, containers, in_string, escaped, u_rem, started, last_sig = state
        if done < len(parts):
            in_string, escaped, u_rem, started, last_sig = _scan_json_state(
                "".join(parts[done:]), containers, in_string, escaped, u_rem, started, last_sig,
            )
            self._arg_scan[slot] = (len(parts), containers, in_string, escaped, u_rem, started, last_sig)
        return containers, in_string, escaped, u_rem, started, last_sig

    def _arguments_closed(self, slot: int) -> bool:
        """Structural completion (brackets balanced outside strings), not strict JSON validity."""
        containers, in_string, _, _, started, _ = self._scan_arguments(slot)
        return started and not containers and not in_string

    def _arguments_open(self, slot: int) -> bool:
        """Whether argument JSON has started on ``slot`` and is still structurally open."""
        containers, in_string, _, _, started, _ = self._scan_arguments(slot)
        return started and (bool(containers) or in_string)

    def _can_continue_arguments(self, slot: int, delta_args: str) -> bool:
        """Whether ``delta_args`` is structurally compatible with ``slot``'s accumulated JSON prefix."""
        containers, in_string, escaped, u_rem, started, last_sig = self._scan_arguments(slot)
        if not in_string and not delta_args.strip(_JSON_WS):
            return True
        if started and not containers and not in_string:
            return False
        stack = list(containers)
        for ch in delta_args:
            if in_string:
                valid, in_string, escaped, u_rem = _step_json_string(ch, escaped, u_rem)
                if not valid:
                    return False
                if not in_string:
                    last_sig = '"'
                continue
            if ch in _JSON_WS:
                continue
            if not _json_token_allowed(ch, last_sig, stack, started):
                return False
            if ch in ("{", "["):
                stack.append(ch)
                started, last_sig = True, ch
            elif ch == '"':
                in_string = True
            elif ch in ("}", "]"):
                if not stack:
                    return False
                stack.pop()
                last_sig = ch
            else:
                last_sig = ch
        return True

    def _continues_slot(self, tc_delta, slot: int, *, allow_completed_ws: bool = False) -> bool:
        """Whether ``tc_delta`` continues an existing slot rather than opening a new call."""
        tc_fn = getattr(tc_delta, "function", None)
        delta_name = getattr(tc_fn, "name", None)
        delta_args = getattr(tc_fn, "arguments", None)
        if delta_args and not self._can_continue_arguments(slot, delta_args):
            return False
        if (
            allow_completed_ws
            and not (delta_args or "").strip(_JSON_WS)
            and delta_name == self.acc[slot]["function"]["name"]
            and self._arguments_closed(slot)
        ):
            return True
        return not self.acc[slot]["function"]["name"] or not self._starts_new_call(tc_delta, slot)

    def _indexless_slot(self, tc_delta, tc_id: Optional[str]) -> Optional[int]:
        """Resolve an indexless delta by unique ID first, then lone active nonzero stream."""
        if tc_id and (matches := self._slots_by_id.get(tc_id)):
            # A duplicate or rejected historical ID match must never fall through
            # to lone-nonzero inference against an unrelated open slot.
            if len(matches) != 1:
                return None
            slot = next(iter(matches))
            return slot if self._continues_slot(tc_delta, slot, allow_completed_ws=True) else None
        if len(self._active_slot_by_idx) != 1:
            return None
        only_index, slot = next(iter(self._active_slot_by_idx.items()))
        if only_index == 0:
            return None
        tc_fn = getattr(tc_delta, "function", None)
        delta_name = getattr(tc_fn, "name", None)
        delta_args = getattr(tc_fn, "arguments", None)
        _, in_string, _, _, _, _ = self._scan_arguments(slot)
        stripped = (delta_args or "").lstrip(_JSON_WS)
        # Inside an open string, an unnamed bare '{' prefix (without escaped JSON quotes) or
        # pure whitespace is indistinguishable from a new call's JSON object and stays on slot 0.
        if in_string and not delta_name and delta_args and (
            not stripped or (stripped.startswith("{") and '\\"' not in stripped)
        ):
            return None
        if tc_id:
            # Every truthy tc_id here is unseen: it may continue the lone nonzero slot
            # only as a non-whitespace, structurally compatible unnamed argument fragment
            # (LM Studio / Kimi rotating IDs) while that slot's arguments are open.
            if (
                delta_name
                or not delta_args
                or not stripped
                or not self._arguments_open(slot)
                or not self._can_continue_arguments(slot, delta_args)
            ):
                return None
            return slot
        # An ID-less delta may supply a late first name or continue structurally compatible open arguments.
        return slot if self._continues_slot(tc_delta, slot) else None

    def _slot_for_delta(self, tc_delta, tc_id: Optional[str]) -> int:
        raw_idx = getattr(tc_delta, "index", None)
        if raw_idx is None:
            inferred = self._indexless_slot(tc_delta, tc_id)
            if inferred is not None:
                return inferred
            raw_idx = 0

        slot = self._active_slot_by_idx.setdefault(raw_idx, raw_idx)
        previous_id = self.acc.get(slot, {}).get("id")
        if tc_id and previous_id and tc_id != previous_id and self._starts_new_call(tc_delta, slot):
            slot = max(self.acc, default=-1) + 1
            self._active_slot_by_idx[raw_idx] = slot
        return slot

    def feed(self, tc_delta) -> Optional[str]:
        """Merge one delta; return the tool name the first time it is complete."""
        tc_id = getattr(tc_delta, "id", None)
        if isinstance(tc_id, int):  # Poolside sends integer ids
            tc_id = str(tc_id)
        idx = self._slot_for_delta(tc_delta, tc_id)

        entry = self.acc.setdefault(
            idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}, "extra_content": None},
        )
        parts = self._argument_parts.setdefault(idx, [])
        if tc_id and tc_id != entry["id"]:
            old_id = entry["id"]
            if old_id:
                old_slots = self._slots_by_id[old_id]
                old_slots.discard(idx)
                if not old_slots:
                    del self._slots_by_id[old_id]
            entry["id"] = tc_id
            self._slots_by_id.setdefault(tc_id, set()).add(idx)
        tc_function = getattr(tc_delta, "function", None)
        if tc_function:
            if getattr(tc_function, "name", None):
                # Assignment, not +=: names arrive complete and some providers (MiniMax via
                # NVIDIA NIM) resend the full name every chunk — += gives "read_fileread_file".
                entry["function"]["name"] = tc_function.name
            if getattr(tc_function, "arguments", None):
                parts.append(tc_function.arguments)
            # Some gateways sign Gemini 3 calls inside ``function``.
            if isinstance(fn_sig := field(tc_function, "thought_signature"), str) and fn_sig:
                entry["thought_signature"] = fn_sig
        extra = getattr(tc_delta, "extra_content", None)
        if extra is None and hasattr(tc_delta, "model_extra"):
            extra = (tc_delta.model_extra if isinstance(tc_delta.model_extra, dict) else {}).get("extra_content")
        if extra is not None:
            from agent.chat_completion_helpers import _dump_if_model
            entry["extra_content"] = _dump_if_model(extra)
        name = entry["function"]["name"]
        if name and idx not in self._notified:
            self._notified.add(idx)
            return name
        return None
