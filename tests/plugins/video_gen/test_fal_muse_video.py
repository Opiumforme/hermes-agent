"""Muse Video 2 through ``video_generate``: every operation reaches its endpoint with a body fal's schema accepts, on both
routes, and a setting the endpoint cannot honour is refused before anything is uploaded or submitted."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from plugins.video_gen import fal as fal_plugin
from tools import video_generation_tool as tool
from tools.managed_tool_gateway import ManagedToolGatewayConfig

SCHEMAS = json.loads(Path(__file__).with_name("fal_muse_video_schemas.json").read_text(encoding="utf-8"))["schemas"]
IMG, VID, AUD = "https://example.org/i.png", "https://example.org/v.mp4", "https://example.org/a.mp3"


@pytest.fixture(params=[False, True], ids=["direct", "managed"])
def call(request, monkeypatch):
    """``call(**args) -> (result, jobs, uploads)`` through the real handler; only the network edges are faked."""
    jobs, uploads = [], []
    gateway = ManagedToolGatewayConfig(vendor="fal-queue", gateway_origin="https://gw.example", nous_user_token="t",
                                       managed_mode=True) if request.param else None
    provider = fal_plugin.FALVideoGenProvider()
    monkeypatch.setenv("FAL_VIDEO_MODEL", "muse-video-2")
    monkeypatch.setattr(tool, "_resolve_active_provider", lambda: provider)
    monkeypatch.setattr(fal_plugin, "_fal_video_available", lambda: True)
    monkeypatch.setattr(fal_plugin, "_load_fal_client", object)
    monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: gateway)
    monkeypatch.setattr(fal_plugin, "_submit_fal_video_request", lambda endpoint, body: jobs.append((endpoint, body)) or object())
    monkeypatch.setattr("tools.fal_common.wait_fal_queue_result", lambda handle: {"video": {"url": "https://example.org/out.mp4"}})
    for route in ("_upload_managed", "_upload_direct"):
        monkeypatch.setattr(f"tools.fal_media_inputs.{route}", lambda *a, **k: uploads.append(a) or IMG)
    monkeypatch.setattr("tools.fal_media_inputs._managed_token", lambda: "t")
    return lambda **args: (json.loads(tool._handle_video_generate({"prompt": "go", **args})), jobs, uploads)


@pytest.mark.parametrize(("args", "leaf", "fields"), [
    ({}, "text", {"aspect_ratio": "16:9"}),
    ({"duration": 30, "aspect_ratio": "21:9"}, "text", {"duration": 30, "aspect_ratio": "21:9"}),
    ({"image_url": IMG, "duration": 4}, "image", {"image_url": IMG, "duration": 4}),  # omitted aspect follows the image
    ({"image_url": IMG, "aspect_ratio": "9:16"}, "image", {"image_url": IMG, "aspect_ratio": "9:16"}),
    ({"reference_image_urls": [IMG] * 20, "reference_audio_urls": [AUD] * 5}, "reference",
     {"reference_image_urls": [IMG] * 20, "reference_audio_urls": [AUD] * 5, "aspect_ratio": "16:9"}),
    ({"reference_audio_urls": [AUD]}, "reference", {"reference_audio_urls": [AUD], "aspect_ratio": "16:9"}),
    ({"reference_video_urls": [VID]}, "video", {"video_urls": [VID]}),  # omitted aspect follows the clip
    ({"reference_video_urls": [VID, VID + "?2"], "reference_image_urls": [IMG], "reference_audio_urls": [AUD], "duration": 12,
      "aspect_ratio": "1:1"}, "video",
     {"video_urls": [VID, VID + "?2"], "reference_image_urls": [IMG], "reference_audio_urls": [AUD], "duration": 12, "aspect_ratio": "1:1"}),
])
def test_each_operation_sends_exactly_what_was_asked(call, args, leaf, fields):
    result, jobs, _uploads = call(**args)
    assert result["success"] is True, result
    (endpoint, body), = jobs
    assert endpoint == f"meta/muse-video-2/{leaf}-to-video"
    assert body == {"prompt": "go", "resolution": "720p", **fields}
    schema = SCHEMAS[endpoint]
    assert set(body) <= set(schema["properties"]) and set(schema["required"]) <= set(body)


@pytest.mark.parametrize("args", [
    {"duration": 3}, {"duration": 31}, {"resolution": "1080p"}, {"aspect_ratio": "3:2"}, {"seed": 7}, {"negative_prompt": "blur"},
    {"audio": False}, {"prompt": "x" * 32001}, {"image_url": IMG, "prompt": "x" * 31965}, {"image_url": IMG, "end_image_url": IMG},
    {"reference_video_urls": [VID] * 6}, {"reference_image_urls": [IMG] * 21}, {"reference_audio_urls": [AUD] * 6},
    {"reference_video_urls": [VID], "duration": 45}, {"reference_video_urls": [VID], "image_url": IMG},
    {"reference_video_urls": [VID, " "]}, {"reference_video_urls": [VID], "model_options": {"task": "editing"}}, {"video_url": VID},
    {"reference_image_urls": ["data:image/png;base64,iVBORw0KGgo="], "reference_video_urls": ["/nonexistent/clip.mp4"]},
])
def test_what_the_endpoint_cannot_honour_never_becomes_a_billed_job(call, args):
    result, jobs, uploads = call(**args)
    assert result.get("error") and not result.get("success"), result
    assert jobs == [] and uploads == []


def test_catalog_bounds_are_the_endpoints_own_and_the_schema_says_omitted_framing_follows_the_input(call):
    family = fal_plugin.FAL_FAMILIES["muse-video-2"]
    refs = fal_plugin.references.REFERENCE_SPECS["muse-video-2"]
    for endpoint, schema in SCHEMAS.items():
        props = schema["properties"]
        modality = endpoint.rsplit("/", 1)[1].split("-")[0].replace("video", "reference")
        assert props["prompt"]["maxLength"] == family["prompt_limits"][modality]
        assert (props["duration"]["minimum"], props["duration"]["maximum"]) == family["durations"]
        assert tuple(props["resolution"]["enum"]) == family["resolutions"]
        aspects = next(p for p in props["aspect_ratio"].get("anyOf", [props["aspect_ratio"]]) if "enum" in p)
        assert set(aspects["enum"]) == set(family["aspect_ratios"])
        for kind, key in refs.keys.items():
            assert props.get(key, {}).get("maxItems", refs.direct[kind]) == refs.direct[kind]
    advertised = tool._build_dynamic_video_schema()
    params = advertised["parameters"]["properties"]
    assert [params[f"reference_{k}_urls"]["maxItems"] for k in ("image", "video", "audio")] == [20, 5, 5]
    assert "default" not in params["aspect_ratio"] and "reference_video_urls" in advertised["description"]
    assert not {"seed", "audio", "negative_prompt", "end_image_url", "video_url", "model_options"} & set(params)
