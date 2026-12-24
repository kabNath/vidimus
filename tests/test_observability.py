"""A5 -- provenance, ingestion bounds, observability.

The tests assert that the defaults claim less, not more: an unmarked trace is
unattested, an unbounded receiver is refused, and an attestation will not
silently cover network-ingested leaves.
"""

import json

import pytest

from vidimus.audit.schemas import Trace
from vidimus.observability import (
    PROVENANCE_KEY,
    IngestionPolicy,
    ObservabilitySnapshot,
    assert_attestable,
    mark_provenance,
    provenance_of,
    provenance_summary,
)


def _t(ws="w"):
    return Trace(workspace=ws)


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def test_an_unmarked_trace_is_unattested_not_local():
    """The default must claim less. A trace written before this field existed
    has unknown provenance, not local provenance."""
    assert provenance_of(_t()) == "unattested"


def test_provenance_lives_in_metadata_not_in_the_schema():
    """Trace forbids extras and its canonical bytes are fixed: a new field
    would invalidate every attestation signed before the change."""
    t = mark_provenance(_t(), "local")
    assert PROVENANCE_KEY in t.metadata
    assert "provenance" not in Trace.model_fields


def test_marking_does_not_break_the_canonical_form():
    from vidimus.audit.canonical import canonicalize

    t = mark_provenance(_t(), "local")
    blob = canonicalize(json.loads(t.model_dump_json()))
    assert isinstance(blob, bytes) and b"vidimus.provenance" in blob


def test_relabelling_provenance_is_refused():
    """A trace that arrived over the network cannot become local later."""
    t = mark_provenance(_t(), "ingested_otlp")
    with pytest.raises(ValueError, match="refusing to relabel"):
        mark_provenance(t, "local")
    # re-marking with the SAME source is idempotent, not an error
    mark_provenance(t, "ingested_otlp")


def test_unknown_provenance_values_are_refused():
    with pytest.raises(ValueError, match="unknown provenance"):
        mark_provenance(_t(), "trustworthy")


def test_a_corrupt_provenance_record_reads_as_unattested():
    t = _t()
    t.metadata[PROVENANCE_KEY] = "not a dict"
    assert provenance_of(t) == "unattested"
    t.metadata[PROVENANCE_KEY] = {"source": "invented"}
    assert provenance_of(t) == "unattested"


def test_summary_leads_with_the_weakest_link_not_the_majority():
    traces = [mark_provenance(_t(), "local") for _ in range(9)]
    traces.append(mark_provenance(_t(), "ingested_otlp"))
    s = provenance_summary(traces)
    assert s["weakest"] == "ingested_otlp"
    assert "as strong as that link" in s["summary"]
    assert "not that they record what the agent actually did" in s["summary"]


def test_summary_of_nothing_says_so():
    assert provenance_summary([])["summary"] == "no traces"


# ---------------------------------------------------------------------------
# The attestation floor
# ---------------------------------------------------------------------------
def test_attesting_network_traces_is_refused_by_default():
    """A signature over ingested leaves is valid and says nothing about where
    they came from; admitting them must be deliberate."""
    traces = [mark_provenance(_t(), "local"), mark_provenance(_t(), "ingested_otlp")]
    with pytest.raises(ValueError, match="below the 'local' provenance floor"):
        assert_attestable(traces)


def test_the_floor_can_be_lowered_deliberately():
    traces = [mark_provenance(_t(), "ingested_otlp")]
    assert_attestable(traces, minimum="ingested_otlp")
    with pytest.raises(ValueError):
        assert_attestable(traces, minimum="imported")


def test_unmarked_traces_do_not_pass_the_floor():
    with pytest.raises(ValueError, match="unattested"):
        assert_attestable([_t()])


def test_the_refusal_names_offenders_and_caps_the_list():
    traces = [mark_provenance(_t(), "ingested_otlp") for _ in range(9)]
    with pytest.raises(ValueError) as e:
        assert_attestable(traces)
    assert "9 of 9" in str(e.value)
    assert "..." in str(e.value)


def test_unknown_floor_is_refused():
    with pytest.raises(ValueError, match="unknown minimum"):
        assert_attestable([], minimum="very_local")


# ---------------------------------------------------------------------------
# Ingestion policy
# ---------------------------------------------------------------------------
def test_ingestion_requires_a_token_by_default():
    """OTLP writes into the audit store, so an open port writes audit leaves."""
    with pytest.raises(RuntimeError, match="requires a token"):
        IngestionPolicy().validate()
    IngestionPolicy(token="t" * 32).validate()


def test_open_ingestion_may_not_bind_every_interface():
    with pytest.raises(RuntimeError, match=r"refusing to bind 0\.0\.0\.0"):
        IngestionPolicy(allow_unauthenticated=True, bind_host="0.0.0.0").validate()
    IngestionPolicy(allow_unauthenticated=True).validate()  # 127.0.0.1 default


def test_the_default_bind_is_loopback_not_every_interface():
    assert IngestionPolicy().bind_host == "127.0.0.1"


def test_limits_must_be_positive():
    with pytest.raises(ValueError, match="max_payload_bytes must be positive"):
        IngestionPolicy(token="t" * 32, max_payload_bytes=0).validate()


def test_policy_describes_the_provenance_it_assigns():
    d = IngestionPolicy(token="t" * 32).describe()
    assert d["ingested_provenance"] == "ingested_otlp"
    assert "below the default attestation floor" in d["note"]


# ---------------------------------------------------------------------------
# Observability counters
# ---------------------------------------------------------------------------
def test_counters_are_scoped_to_the_service_not_the_audited_system():
    s = ObservabilitySnapshot()
    s.requests = 10
    s.reject("bad_token")
    s.reject("bad_token")
    s.reject("payload_too_large")
    d = s.to_dict()
    assert d["accepted"] == 7
    assert d["rejected"] == {"bad_token": 2, "payload_too_large": 1}
    assert d["rejection_rate"] == 0.3
    assert "not metrics about any audited system" in d["scope"]


def test_rejection_rate_is_none_before_any_request():
    assert ObservabilitySnapshot().to_dict()["rejection_rate"] is None


# ---------------------------------------------------------------------------
# The hardened receiver, exercised over HTTP
# ---------------------------------------------------------------------------
fastapi = pytest.importorskip("fastapi")


@pytest.fixture
def secured():
    from vidimus.observability import secure_otlp_receiver
    from vidimus.storage.memory import InMemoryStore

    store = InMemoryStore()
    recv = secure_otlp_receiver("ws", policy=IngestionPolicy(token="k" * 32), store=store)
    from fastapi.testclient import TestClient

    return TestClient(recv.app), store, recv


AUTH = {"Authorization": "Bearer " + "k" * 32}
SPAN_PAYLOAD = {
    "resourceSpans": [
        {
            "resource": {"attributes": []},
            "scopeSpans": [
                {
                    "spans": [
                        {
                            "traceId": "a" * 32,
                            "spanId": "b" * 16,
                            "name": "op",
                            "startTimeUnixNano": "1",
                            "endTimeUnixNano": "2",
                            "attributes": [],
                        }
                    ]
                }
            ],
        }
    ]
}


def test_the_endpoint_actually_enforces_auth(secured):
    """This test found a real defect: `from __future__ import annotations`
    made FastAPI unable to resolve the handler's Request type, so every call
    returned 422 for a missing query parameter and the auth check never ran.
    A unit test of the policy object would not have caught it."""
    client, _, _ = secured
    assert client.post("/v1/traces", json={}).status_code == 401
    assert (
        client.post(
            "/v1/traces", json={}, headers={"Authorization": "Bearer " + "w" * 20}
        ).status_code
        == 401
    )


def test_an_authenticated_call_is_stored_and_stamped(secured):
    client, store, _ = secured
    res = client.post("/v1/traces", json=SPAN_PAYLOAD, headers=AUTH)
    assert res.status_code == 200
    assert res.json()["provenance"] == "ingested_otlp"
    assert store.count("ws") == 1


def test_an_oversized_payload_is_rejected_with_413():
    from fastapi.testclient import TestClient

    from vidimus.observability import secure_otlp_receiver
    from vidimus.storage.memory import InMemoryStore

    recv = secure_otlp_receiver(
        "ws", policy=IngestionPolicy(token="k" * 32, max_payload_bytes=50), store=InMemoryStore()
    )
    r = TestClient(recv.app).post("/v1/traces", json=SPAN_PAYLOAD, headers=AUTH)
    assert r.status_code == 413


def test_too_many_spans_is_rejected():
    from fastapi.testclient import TestClient

    from vidimus.observability import secure_otlp_receiver
    from vidimus.storage.memory import InMemoryStore

    many = {
        "resourceSpans": [
            {
                "resource": {"attributes": []},
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "a" * 32,
                                "spanId": "b" * 16,
                                "name": "op",
                                "startTimeUnixNano": "1",
                                "endTimeUnixNano": "2",
                                "attributes": [],
                            }
                        ]
                        * 40
                    }
                ],
            }
        ]
    }
    recv = secure_otlp_receiver(
        "ws", policy=IngestionPolicy(token="k" * 32, max_spans_per_request=5), store=InMemoryStore()
    )
    r = TestClient(recv.app).post("/v1/traces", json=many, headers=AUTH)
    assert r.status_code == 413


def test_rejections_are_counted_by_reason(secured):
    client, _, _recv = secured
    client.post("/v1/traces", json={})
    client.post("/v1/traces", json={}, headers={"Authorization": "Bearer " + "w" * 20})
    counts = client.get("/observability", headers=AUTH).json()["service"]["rejected"]
    assert counts == {"missing_token": 1, "bad_token": 1}


def _client(**policy):
    from fastapi.testclient import TestClient

    from vidimus.observability import secure_otlp_receiver
    from vidimus.storage.memory import InMemoryStore

    store = InMemoryStore()
    recv = secure_otlp_receiver(
        "ws", policy=IngestionPolicy(**{"token": "k" * 32, **policy}), store=store
    )
    return TestClient(recv.app), store


def test_the_service_counters_need_the_token(secured):
    client, _, _ = secured
    assert client.get("/observability").status_code == 401
    assert client.get("/observability", headers=AUTH).status_code == 200


def test_a_token_that_is_not_ascii_is_refused_not_a_crash(secured):
    """REGRESSION: compare_digest raises TypeError on it, answered as a 500."""
    client, _, _ = secured
    r = client.post("/v1/traces", json={}, headers={"Authorization": "Bearer é".encode()})
    assert r.status_code == 401


def test_a_body_is_refused_before_it_has_all_been_read():
    """REGRESSION: the limit was applied once the whole body was in memory."""
    client, store = _client(max_payload_bytes=1000)
    sent = 0

    def chunks():
        nonlocal sent
        for _ in range(1000):
            sent += 100
            yield b" " * 100

    r = client.post("/v1/traces", content=chunks(), headers=AUTH)
    assert r.status_code == 413
    assert store.count("ws") == 0


def test_a_large_attribute_is_refused_wherever_it_is():
    """REGRESSION: max_attribute_bytes was announced and never applied."""
    import copy

    client, store = _client(max_attribute_bytes=200)
    assert client.post("/v1/traces", json=SPAN_PAYLOAD, headers=AUTH).status_code == 200
    big = [{"key": "k", "value": {"stringValue": "x" * 200}}]
    resource = copy.deepcopy(SPAN_PAYLOAD)
    resource["resourceSpans"][0]["resource"] = {"attributes": big}
    span = copy.deepcopy(SPAN_PAYLOAD)
    span["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"] = big
    event = copy.deepcopy(SPAN_PAYLOAD)
    event["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["events"] = [{"attributes": big}]
    for payload in (resource, span, event):
        r = client.post("/v1/traces", json=payload, headers=AUTH)
        assert (r.status_code, "attribute" in r.json()["detail"]) == (413, True)
    assert store.count("ws") == 1


@pytest.mark.parametrize("body", [b"[]", b'"x"', b'{"resourceSpans": 3}', b"[" * 100_000, b"\xff"])
def test_a_body_that_is_not_otlp_is_a_client_error(body):
    client, store = _client()
    r = client.post("/v1/traces", content=body, headers=AUTH)
    assert r.status_code == 400
    assert store.count("ws") == 0


def test_a_short_token_and_an_open_network_address_are_refused():
    with pytest.raises(RuntimeError, match="shorter than 32"):
        IngestionPolicy(token="t" * 31).validate()
    for host in ("0.0.0.0", "::", "10.0.0.5"):
        with pytest.raises(RuntimeError, match="refusing to bind"):
            IngestionPolicy(allow_unauthenticated=True, bind_host=host).validate()
    IngestionPolicy(allow_unauthenticated=True, bind_host="::1").validate()
