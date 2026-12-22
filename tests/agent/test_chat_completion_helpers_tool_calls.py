"""Slot assignment of streamed tool calls with reused or missing indices."""

from types import SimpleNamespace

from agent.chat_completion_helpers_relay import RelayChatAccumulator
from agent.chat_completion_helpers_tool_calls import _ToolCallAccumulator


def _calls(*deltas):
    acc = _ToolCallAccumulator()
    for tc_id, name, args in deltas:
        acc.feed(SimpleNamespace(index=0, id=tc_id, function=SimpleNamespace(name=name, arguments=args)))
    return [(e["function"]["name"], e["function"]["arguments"]) for _, e in sorted(acc.materialize().items())]


def test_nameless_fragments_with_fresh_ids_stay_one_call():
    # LM Studio / Kimi: fresh id on every argument fragment, name only on the first (#5254).
    assert _calls(
        ("701601222", "terminal", ""),
        ("tool-call-1", None, '{"com'),
        ("tool-call-2", None, 'mand": '),
        ("tool-call-3", None, '"ls"}'),
    ) == [("terminal", '{"command": "ls"}')]


def test_same_name_fresh_id_splits_only_after_complete_arguments():
    # A name resent on each fragment continues the call (MiniMax); a same-name delta after
    # closed arguments is a second parallel call (Ollama), even when the first is only repairable
    # JSON (trailing comma) or has brackets inside a string; a different name always splits.
    assert _calls(
        ("mm-1", "terminal", '{"command": '),
        ("mm-2", "terminal", '"echo \\"}{\\""}'),
        ("mm-3", "terminal", '{"command": "pwd",}'),
        ("mm-4", "terminal", '{"command": "ls"}'),
        ("mm-5", "read_file", "{}"),
    ) == [
        ("terminal", '{"command": "echo \\"}{\\""}'),
        ("terminal", '{"command": "pwd",}'),
        ("terminal", '{"command": "ls"}'),
        ("read_file", "{}"),
    ]


def test_indexless_fragments_continue_a_lone_nonzero_call():
    acc = _ToolCallAccumulator()
    acc.feed(SimpleNamespace(index=4, id="a", function=SimpleNamespace(name="read_file", arguments='{"pa')))
    acc.feed(SimpleNamespace(function=SimpleNamespace(arguments='th":"')))
    acc.feed(SimpleNamespace(index=None, id="fresh", function=SimpleNamespace(arguments='notes"}')))
    assert [(e["id"], e["function"]["arguments"]) for e in acc.materialize().values()] == [
        ("fresh", '{"path":"notes"}'),
    ]


def test_indexless_names_without_ids_split_only_at_call_boundaries():
    for name, args in (("terminal", '{"command":"pwd"}'), ("read_file", '{"path":"other"}')):
        acc = _ToolCallAccumulator()
        acc.feed(SimpleNamespace(index=4, id="a", function=SimpleNamespace(arguments='{"pa')))
        # The first name can arrive late and repeat while arguments are open.
        acc.feed(SimpleNamespace(function=SimpleNamespace(name="read_file", arguments='th":"')))
        acc.feed(SimpleNamespace(function=SimpleNamespace(name="read_file", arguments='notes"}')))
        acc.feed(SimpleNamespace(function=SimpleNamespace(name=name, arguments=args)))
        assert [e["function"] for e in acc.materialize().values()] == [
            {"name": "read_file", "arguments": '{"path":"notes"}'},
            {"name": name, "arguments": args},
        ]


def test_indexless_repeated_ids_resume_their_own_slots_without_redirecting_indexed_tails():
    # A and B can share a raw index, but an ID-only continuation of A must not
    # steal the next explicitly indexed fragment of B.
    for first_index, second_index in ((0, 0), (0, 4), (0, None), (4, None)):
        acc = _ToolCallAccumulator()
        for index, call_id, name, args in (
            (first_index, "a", "read_file", '{"path":"'),
            (second_index, "b", "terminal", '{"command":"'),
            (None, "a", None, 'notes'),
            (None, "b", None, "ls"),
            (None, "a", None, '"}') if first_index == 0 else (first_index, None, None, '"}'),
            (second_index, None, None, '"}'),
        ):
            acc.feed(SimpleNamespace(index=index, id=call_id, function=SimpleNamespace(name=name, arguments=args)))
        assert [(e["id"], e["function"]["arguments"]) for e in acc.materialize().values()] == [
            ("a", '{"path":"notes"}'),
            ("b", '{"command":"ls"}'),
        ]


def test_ambiguous_indexless_fragments_keep_the_index_zero_fallback():
    # Open the nonzero slot first: picking the first matching ID or the first
    # active stream would send the continuation to the wrong call.
    for tail_id in ("duplicate", None):
        acc = _ToolCallAccumulator()
        for index, call_id, args in ((3, "duplicate", "{}"), (0, "duplicate", "{"), (None, tail_id, "}")):
            acc.feed(SimpleNamespace(index=index, id=call_id, function=SimpleNamespace(arguments=args)))
        assert [entry["function"]["arguments"] for entry in acc.materialize().values()] == ["{}", "{}"]


def _run_both_consumers(rows):
    acc = _ToolCallAccumulator()
    relay = RelayChatAccumulator()
    for index, call_id, name, args in rows:
        acc.feed(SimpleNamespace(index=index, id=call_id, function=SimpleNamespace(name=name, arguments=args)))
        tc = {"id": call_id, "function": {"arguments": args}}
        if index is not None:
            tc["index"] = index
        if name:
            tc["function"]["name"] = name
        relay.observe({"choices": [{"delta": {"tool_calls": [tc]}}]})
    chat_out = [(e["id"], e["function"]["name"], e["function"]["arguments"]) for _, e in sorted(acc.materialize().items())]
    relay_out = [
        (e["id"], e["function"]["name"], e["function"]["arguments"])
        for e in relay.finalize()["choices"][0]["message"]["tool_calls"]
    ]
    assert chat_out == relay_out
    return chat_out


def test_fresh_id_only_header_does_not_overwrite_nonzero_slot():
    # A fresh ID-only header (no arguments) must never overwrite a completed, zero-arg, or
    # interleaved open nonzero slot, while open-argument fragments still continue the slot.
    assert _run_both_consumers([
        (4, "a", "read_file", '{"path":"notes"}'),
        (None, "b", None, ""),
        (None, "b", "terminal", '{"command":"ls"}'),
    ]) == [
        ("b", "terminal", '{"command":"ls"}'),
        ("a", "read_file", '{"path":"notes"}'),
    ]
    assert _run_both_consumers([
        (4, "a", "get_time", ""),
        (None, "b", None, ""),
        (None, "b", "list", "{}"),
    ]) == [
        ("b", "list", "{}"),
        ("a", "get_time", ""),
    ]
    # Interleaved open nonzero call with same-name and different-name fresh ID-only headers.
    assert _run_both_consumers([
        (4, "a", "terminal", '{"command":"'),
        (None, "b", None, ""),
        (None, "b", "terminal", '{"command":"ls"}'),
        (4, None, None, 'pwd"}'),
    ]) == [
        ("b", "terminal", '{"command":"ls"}'),
        ("a", "terminal", '{"command":"pwd"}'),
    ]
    assert _run_both_consumers([
        (4, "a", "read_file", '{"path":"'),
        (None, "b", None, ""),
        (None, "b", "terminal", '{"command":"ls"}'),
        (4, None, None, 'notes"}'),
    ]) == [
        ("b", "terminal", '{"command":"ls"}'),
        ("a", "read_file", '{"path":"notes"}'),
    ]
    # Fresh same-name indexless call before nonzero call's arguments begin must stay separate.
    assert _run_both_consumers([
        (4, "a", "terminal", ""),
        (None, "b", "terminal", '{"command":"ls"}'),
        (4, None, None, '{"command":"pwd"}'),
    ]) == [
        ("b", "terminal", '{"command":"ls"}'),
        ("a", "terminal", '{"command":"pwd"}'),
    ]
    # Fresh unnamed args before a nonzero call's arguments begin (with late name) must stay separate.
    assert _run_both_consumers([
        (4, "a", "terminal", ""),
        (None, "b", None, '{"path":"notes"}'),
        (None, "b", "read_file", ""),
        (4, None, None, '{"command":"pwd"}'),
    ]) == [
        ("b", "read_file", '{"path":"notes"}'),
        ("a", "terminal", '{"command":"pwd"}'),
    ]
    # Fresh unnamed complete JSON object against an open nonzero call must stay separate.
    assert _run_both_consumers([
        (4, "a", "terminal", "{"),
        (None, "b", None, '{"path":"notes"}'),
        (None, "b", "read_file", ""),
        (4, None, None, '"command":"pwd"}'),
    ]) == [
        ("b", "read_file", '{"path":"notes"}'),
        ("a", "terminal", '{"command":"pwd"}'),
    ]
    # Anonymous arguments after a completed nonzero call must not append to the closed call.
    assert _run_both_consumers([
        (4, "a", "terminal", '{"command":"ls"}'),
        (None, None, None, '{"path":"notes"}'),
        (None, None, "read_file", ""),
    ]) == [
        ("", "read_file", '{"path":"notes"}'),
        ("a", "terminal", '{"command":"ls"}'),
    ]
    # Fresh ID and anonymous partial JSON object prefixes against '{' must stay separate.
    for second_id, expected_id in (("b", "b"), (None, "")):
        assert _run_both_consumers([
            (4, "a", "terminal", "{"),
            (None, second_id, None, '{"pa'),
            (None, second_id, "read_file", 'th":"notes"}'),
            (4, None, None, '"command":"pwd"}'),
        ]) == [
            (expected_id, "read_file", '{"path":"notes"}'),
            ("a", "terminal", '{"command":"pwd"}'),
        ]
    # ID-less same-name call with incompatible object prefix against '{' must stay separate.
    assert _run_both_consumers([
        (4, "a", "terminal", "{"),
        (None, None, "terminal", '{"command":"ls"}'),
        (4, None, None, '"command":"pwd"}'),
    ]) == [
        ("", "terminal", '{"command":"ls"}'),
        ("a", "terminal", '{"command":"pwd"}'),
    ]
    # Repeated historical ID with unnamed arguments after completed call must not corrupt closed slot.
    assert _run_both_consumers([
        (4, "a", "terminal", "{}"),
        (4, "b", "terminal", "{"),
        (None, "a", None, '{"path":"x"}'),
        (None, "a", "read_file", ""),
        (4, None, None, "}"),
    ]) == [
        ("a", "read_file", '{"path":"x"}'),
        ("a", "terminal", "{}"),
        ("b", "terminal", "{}"),
    ]
    # Fresh indexless JSON object must not corrupt an open JSON string, while escaped JSON continues it.
    assert _run_both_consumers([
        (4, "a", "terminal", '{"command":"'),
        (None, "b", None, '{"path":"notes"}'),
        (None, "b", "read_file", ""),
        (4, None, None, 'pwd"}'),
    ]) == [
        ("b", "read_file", '{"path":"notes"}'),
        ("a", "terminal", '{"command":"pwd"}'),
    ]
    assert _run_both_consumers([
        (4, "a", "terminal", '{"command":"'),
        (None, "fresh", None, '{\\"path\\":\\"notes\\"}'),
        (4, None, None, '"}'),
    ]) == [
        ("fresh", "terminal", '{"command":"{\\"path\\":\\"notes\\"}"}'),
    ]
    # Empty initial arguments must accept a unique-ID JSON object continuation.
    assert _run_both_consumers([
        (4, "a", "read_file", ""),
        (None, "a", None, '{"path":"notes"}'),
    ]) == [
        ("a", "read_file", '{"path":"notes"}'),
    ]
    # Fresh object after scalar value (number or boolean) must stay separate, while split scalars continue.
    for prefix in ('{"limit":1', '{"ok":true'):
        assert _run_both_consumers([
            (4, "a", "list", prefix),
            (None, "b", None, '{"path":"notes"}'),
            (None, "b", "read_file", ""),
            (4, None, None, "}"),
        ]) == [
            ("b", "read_file", '{"path":"notes"}'),
            ("a", "list", prefix + "}"),
        ]
    assert _run_both_consumers([
        (4, "a", "list", '{"limit":1'),
        (None, "fresh", None, '0,"ok":tr'),
        (4, None, None, "ue}"),
    ]) == [
        ("fresh", "list", '{"limit":10,"ok":true}'),
    ]
    # Trailing RFC 8259 whitespace on a completed call (with or without resent name) stays on that call,
    # while non-RFC whitespace (NBSP) is rejected and pending backslash escapes reject invalid escapes.
    assert _run_both_consumers([
        (4, "a", "read_file", '{"path":"notes"}'),
        (None, "a", None, " \n"),
    ]) == [
        ("a", "read_file", '{"path":"notes"} \n'),
    ]
    for tail_args in (" ", ""):
        assert _run_both_consumers([
            (4, "a", "read_file", "{}"),
            (0, "b", "terminal", '{"cmd":"'),
            (None, "a", "read_file", tail_args),
            (0, None, None, 'ls"}'),
        ]) == [
            ("b", "terminal", '{"cmd":"ls"}'),
            ("a", "read_file", "{}" + tail_args),
        ]
    # Pending backslash escape rejects both '{}' and space from a fresh ID.
    for bad_frag in ("{}", " "):
        assert _run_both_consumers([
            (4, "a", "terminal", '{"cmd":"a\\'),
            (None, "b", None, bad_frag),
            (None, "b", "get_time", ""),
            (4, None, None, 'n"}'),
        ]) == [
            ("b", "get_time", bad_frag),
            ("a", "terminal", '{"cmd":"a\\n"}'),
        ]
    # Incomplete \\uXXXX escape rejects non-hex from a fresh ID while accepting split hex digits.
    assert _run_both_consumers([
        (4, "a", "terminal", '{"cmd":"a\\u00'),
        (None, "b", None, "{}"),
        (None, "b", "get_time", ""),
        (4, None, None, '61"}'),
    ]) == [
        ("b", "get_time", "{}"),
        ("a", "terminal", '{"cmd":"a\\u0061"}'),
    ]
    assert _run_both_consumers([
        (4, "a", "terminal", '{"cmd":"a\\u00'),
        (None, "fresh", None, '61"}'),
    ]) == [
        ("fresh", "terminal", '{"cmd":"a\\u0061"}'),
    ]
    assert _run_both_consumers([
        (4, "a", "read_file", "{}"),
        (None, "a", None, "\u00a0"),
    ]) == [
        ("a", "", "\u00a0"),
        ("a", "read_file", "{}"),
    ]
    # ID-less same-name empty header after a completed call starts a new call instead of being swallowed.
    assert _run_both_consumers([
        (4, "a", "read_file", '{"path":"a"}'),
        (None, None, "read_file", ""),
        (None, None, None, '{"path":"b"}'),
    ]) == [
        ("", "read_file", '{"path":"b"}'),
        ("a", "read_file", '{"path":"a"}'),
    ]
    # Fresh-ID and ID-less empty JSON objects '{}' (single, split '{' + '}', or leading whitespace + '{}')
    # against an open string must stay separate.
    for second_id, expected_id in (("b", "b"), (None, "")):
        for frags in (["{}"], ["{", "}"], [" ", "{}"]):
            rows = [(4, "a", "terminal", '{"command":"')]
            rows.extend((None, second_id, None, frag) for frag in frags)
            rows.extend([(None, second_id, "get_time", ""), (4, None, None, 'pwd"}')])
            assert _run_both_consumers(rows) == [
                (expected_id, "get_time", "".join(frags)),
                ("a", "terminal", '{"command":"pwd"}'),
            ]
    # Legitimate nested-object value with rotating fresh ID still continues the open slot.
    assert _run_both_consumers([
        (4, "a", "read_file", '{"opts": '),
        (None, "fresh", None, '{"limit": 10}'),
        (4, None, None, "}"),
    ]) == [
        ("fresh", "read_file", '{"opts": {"limit": 10}}'),
    ]
    # Open-fragment controls (same ID and rotating fresh ID carrying actual argument bytes).
    assert _run_both_consumers([
        (4, "a", "read_file", '{"pa'),
        (None, "a", None, 'th":"notes"}'),
    ]) == [
        ("a", "read_file", '{"path":"notes"}'),
    ]
    assert _run_both_consumers([
        (4, "a", "read_file", '{"pa'),
        (None, "fresh", None, 'th":"notes"}'),
    ]) == [
        ("fresh", "read_file", '{"path":"notes"}'),
    ]


def test_repeated_indexless_id_after_completed_call_starts_new_call():
    assert _run_both_consumers([
        (None, "a", "terminal", '{"command": "ls"}'),
        (None, "b", "terminal", '{"command": "pwd"}'),
        (None, "a", "terminal", '{"command": "id"}'),
    ]) == [
        ("a", "terminal", '{"command": "ls"}'),
        ("b", "terminal", '{"command": "pwd"}'),
        ("a", "terminal", '{"command": "id"}'),
    ]
    # A rejected historical ID match must not fall through into an unrelated open nonzero slot.
    assert _run_both_consumers([
        (4, "a", "terminal", '{"command":"ls"}'),
        (4, "b", "terminal", '{"command":"'),
        (None, "a", "terminal", '{"command":"id"}'),
        (4, None, None, 'pwd"}'),
    ]) == [
        ("a", "terminal", '{"command":"id"}'),
        ("a", "terminal", '{"command":"ls"}'),
        ("b", "terminal", '{"command":"pwd"}'),
    ]
    # An unidentified open nonzero call must not absorb a fresh ID-only header.
    assert _run_both_consumers([
        (4, None, "terminal", '{"command":"'),
        (None, "b", None, ""),
        (None, "b", "terminal", '{"command":"ls"}'),
        (4, None, None, 'pwd"}'),
    ]) == [
        ("b", "terminal", '{"command":"ls"}'),
        ("", "terminal", '{"command":"pwd"}'),
    ]
    # Duplicate historical IDs on a reused nonzero index must not fall through into an unrelated open slot.
    assert _run_both_consumers([
        (4, "a", "read_file", '{"path":"'),
        (4, "b", "get_time", "{}"),
        (4, "a", "read_file", "{}"),
        (4, "c", "terminal", '{"command":"'),
        (None, "a", None, "notes"),
        (4, None, None, 'pwd"}'),
    ]) == [
        ("a", "", "notes"),
        ("a", "read_file", '{"path":"'),
        ("b", "get_time", "{}"),
        ("a", "read_file", "{}"),
        ("c", "terminal", '{"command":"pwd"}'),
    ]
