"""STREAMING-ADVERT T2 — the server's derived streaming recommendation.

The server alone knows whether a streamed response gets a heartbeat, so it
tells the client whether to ask for one. The rule is the server's own
configuration, not a model property: `sse_keepalive_s > 0` means a stream is
kept alive with an empty-content data CHUNK every `keepalive_s` through the
queue/prefill windows, and `== 0` means that keepalive is OFF (`app.py`'s
silence-warning block states the same reading of 0).

Three layers are tested here:
  * `streaming_payload` — the derived payload (total, never raises, stable key
    set, like its two sibling helpers).
  * the `/health` and `/v1/models` endpoints expose it under the SAME key
    `streaming`, following `safe_prefix_chain`'s precedent.

DELIBERATELY NOT TESTED because it is deliberately NOT PUBLISHED: the engine's
measured pace / any latency estimate. A client-visible latency promise is a
separate decision with its own evidence bar.
"""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from vaayu.server.app import streaming_payload, create_app, ServerConfig

KEYS = {"recommended", "keepalive_s", "reason"}


# ── streaming_payload: the derived rule ──────────────────────────────────────

@pytest.mark.parametrize("keepalive", [10.0, 0.5, 7.5, 30.0, 1, 0.0])
def test_keepalive_s_tracks_the_configured_value(keepalive):
    p = streaming_payload(SimpleNamespace(sse_keepalive_s=keepalive))
    assert p["keepalive_s"] == pytest.approx(float(keepalive))
    assert isinstance(p["keepalive_s"], float)


@pytest.mark.parametrize("keepalive", [10.0, 0.5, 7.5, 30.0, 1])
def test_recommended_is_true_for_every_positive_keepalive(keepalive):
    assert streaming_payload(
        SimpleNamespace(sse_keepalive_s=keepalive))["recommended"] is True


def test_recommended_is_false_exactly_when_the_keepalive_is_off():
    p = streaming_payload(SimpleNamespace(sse_keepalive_s=0.0))
    assert p["recommended"] is False
    assert p["keepalive_s"] == 0.0


def test_key_set_is_stable_across_contrasting_configs():
    assert set(streaming_payload(SimpleNamespace(sse_keepalive_s=10.0))) == KEYS
    assert set(streaming_payload(SimpleNamespace(sse_keepalive_s=0.0))) == KEYS


def test_reason_is_a_nonempty_string_and_differs_between_on_and_off():
    on = streaming_payload(SimpleNamespace(sse_keepalive_s=7.5))["reason"]
    off = streaming_payload(SimpleNamespace(sse_keepalive_s=0.0))["reason"]
    assert isinstance(on, str) and on.strip()
    assert isinstance(off, str) and off.strip()
    assert on != off
    # the on case names the live keepalive value, so the client can read the
    # cadence it is being promised off the advert itself
    assert "7.5" in on


# ── total: never raises, whatever the config ─────────────────────────────────

@pytest.mark.parametrize("cfg", [
    None,
    SimpleNamespace(),                                  # no sse_keepalive_s
    SimpleNamespace(sse_keepalive_s=None),
    SimpleNamespace(sse_keepalive_s="not-a-number"),
    object(),
])
def test_an_unreadable_config_yields_the_keepalive_off_answer_not_a_crash(cfg):
    p = streaming_payload(cfg)
    assert set(p) == KEYS
    assert p["recommended"] is False
    assert p["keepalive_s"] == 0.0
    assert isinstance(p["reason"], str) and p["reason"].strip()


# ── endpoints expose the payload ─────────────────────────────────────────────

def _client(**cfg_overrides):
    from .test_server_app import FakeEngine
    cfg = ServerConfig(model_path="unused", **cfg_overrides)
    return TestClient(create_app(config=cfg, engine=FakeEngine()))


def test_health_exposes_the_streaming_block():
    with _client(sse_keepalive_s=10.0) as c:
        block = c.get("/health").json()["streaming"]
        assert set(block) == KEYS
        assert block["recommended"] is True
        assert block["keepalive_s"] == 10.0


def test_v1_models_exposes_the_streaming_block_under_the_same_key():
    with _client(sse_keepalive_s=10.0) as c:
        block = c.get("/v1/models").json()["data"][0]["streaming"]
        assert set(block) == KEYS
        assert block["recommended"] is True
        assert block["keepalive_s"] == 10.0


def test_both_surfaces_agree_on_a_keepalive_off_server():
    with _client(sse_keepalive_s=0.0) as c:
        health = c.get("/health").json()["streaming"]
        models = c.get("/v1/models").json()["data"][0]["streaming"]
    for block in (health, models):
        assert set(block) == KEYS
        assert block["recommended"] is False
        assert block["keepalive_s"] == 0.0
        assert isinstance(block["reason"], str) and block["reason"].strip()
