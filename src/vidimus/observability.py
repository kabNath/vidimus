"""A5 -- provenance, ingestion limits and observability.

THE PROBLEM THIS SOLVES. `OTLPHttpReceiver` binds 0.0.0.0:4318 with no
authentication and writes whatever it receives straight into the trace store.
For a telemetry collector that is ordinary. For an AUDIT store it is not:
anyone who can reach the port can write traces that later appear in a Merkle
tree and a signed attestation. The signature over that tree is still valid --
it proves the leaves are unmodified -- and it says nothing about where they
came from. That is exactly the gap between integrity and meaning this project
exists to keep visible.

Two things follow, and this module implements both.

1. PROVENANCE IS RECORDED, NEVER ASSUMED. A trace carries how it entered the
   system. `Trace` has `extra="forbid"` and a frozen canonical form, so a new
   field would break every existing attestation and the golden vectors;
   provenance therefore lives under a reserved key in `metadata`, which is
   already part of the signed bytes. A trace with no provenance key reads as
   `unattested` rather than as locally produced -- the safe default is the one
   that claims less.

2. INGESTION IS BOUNDED AND AUTHENTICATED BY DEFAULT. `IngestionPolicy` caps
   payload size, span count and attribute size, and requires a token unless
   one is explicitly waived. The limits exist because an unbounded OTLP
   payload is a memory exhaustion vector against a service whose job is to be
   trustworthy.

WHAT THIS MODULE DOES NOT DO. It does not make an ingested trace
trustworthy. Nothing can: a trace received over the network was produced by
software this process did not run. Marking it `ingested_otlp` is the honest
record of that, and `assert_attestable` refuses to let such traces into an
attestation that claims local provenance.
"""

# NO `from __future__ import annotations` IN THIS MODULE.
#
# It turns every annotation into a string, and FastAPI resolves a route
# handler's annotations through typing.get_type_hints against the MODULE's
# globals. The handler below imports Request and Header locally, so with
# postponed annotations FastAPI could not resolve them and silently treated
# `request: Request` as a query parameter -- every call returned 422 with
# "Field required: query.request" and the auth check never ran. The module
# uses only syntax that Python 3.10 evaluates natively, so the import buys
# nothing here and costs a working endpoint.

import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from vidimus.service import check_token_length, same_token

__all__ = [
    "PROVENANCE_KEY",
    "IngestionPolicy",
    "ObservabilitySnapshot",
    "Provenance",
    "assert_attestable",
    "mark_provenance",
    "provenance_of",
    "provenance_summary",
    "secure_otlp_receiver",
]


# A reserved key inside Trace.metadata. Not a schema field: Trace forbids
# extras and its canonical bytes are fixed, so adding one would invalidate
# every attestation signed before the change.
PROVENANCE_KEY = "vidimus.provenance"

Provenance = Literal["local", "ingested_otlp", "imported", "unattested"]

_TRUST_ORDER: dict[str, int] = {
    "local": 3,  # produced by this process, under this library's control
    "imported": 2,  # loaded from a file this operator chose
    "ingested_otlp": 1,  # arrived over the network from software we did not run
    "unattested": 0,  # provenance unknown
}


def mark_provenance(trace: Any, source: Provenance, *, detail: dict[str, Any] | None = None) -> Any:
    """Record how a trace entered the system, in metadata.

    Returns the trace for chaining. Overwriting an existing provenance is
    refused: a trace that arrived over the network cannot be relabelled local
    by a later call, and allowing it would make the field decorative.
    """
    if source not in _TRUST_ORDER:
        raise ValueError(f"unknown provenance {source!r}; expected one of {sorted(_TRUST_ORDER)}")
    existing = trace.metadata.get(PROVENANCE_KEY)
    if existing is not None and existing.get("source") != source:
        raise ValueError(
            f"trace {getattr(trace, 'trace_id', '?')} already has provenance "
            f"{existing.get('source')!r}; refusing to relabel it {source!r}. "
            f"Provenance records how a trace entered the system, which does "
            f"not change afterwards."
        )
    trace.metadata[PROVENANCE_KEY] = {
        "source": source,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **({"detail": detail} if detail else {}),
    }
    return trace


def provenance_of(trace: Any) -> Provenance:
    """The recorded provenance, or `unattested`.

    An absent key is NOT read as local. A trace written before this field
    existed, or by a path that does not set it, has unknown provenance, and
    the default that claims less is the correct one.
    """
    rec = (getattr(trace, "metadata", None) or {}).get(PROVENANCE_KEY)
    if not isinstance(rec, dict):
        return "unattested"
    source = rec.get("source")
    return source if source in _TRUST_ORDER else "unattested"


def provenance_summary(traces: Iterable[Any]) -> dict[str, Any]:
    """Counts by provenance, with the weakest link named.

    An attestation over a mixed set is only as strong as its weakest leaf, so
    the summary leads with that rather than with the majority.
    """
    counts: dict[str, int] = {}
    for t in traces:
        p = provenance_of(t)
        counts[p] = counts.get(p, 0) + 1
    if not counts:
        return {"counts": {}, "weakest": None, "n": 0, "summary": "no traces"}
    weakest = min(counts, key=lambda p: _TRUST_ORDER[p])
    n = sum(counts.values())
    return {
        "counts": counts,
        "weakest": weakest,
        "n": n,
        "summary": (
            f"{n} traces; weakest provenance is {weakest} "
            f"({counts[weakest]} of them). An attestation over this set is as "
            f"strong as that link, whatever the majority is."
            + (
                ""
                if weakest == "local"
                else " A signature over these leaves proves they are unmodified, "
                "not that they record what the agent actually did."
            )
        ),
    }


def assert_attestable(traces: Sequence[Any], *, minimum: Provenance = "local") -> None:
    """Refuse to attest a set whose provenance is below `minimum`.

    Called before building an attestation that claims a provenance level. The
    default is strict: an attestation that does not say otherwise is read as
    covering locally produced traces, so network-ingested leaves must be
    admitted deliberately, not by omission.
    """
    if minimum not in _TRUST_ORDER:
        raise ValueError(f"unknown minimum {minimum!r}")
    floor = _TRUST_ORDER[minimum]
    offenders = [
        (getattr(t, "trace_id", "?"), provenance_of(t))
        for t in traces
        if _TRUST_ORDER[provenance_of(t)] < floor
    ]
    if offenders:
        shown = ", ".join(f"{tid}:{p}" for tid, p in offenders[:5])
        raise ValueError(
            f"{len(offenders)} of {len(traces)} traces are below the "
            f"'{minimum}' provenance floor ({shown}"
            f"{', ...' if len(offenders) > 5 else ''}). Signing them would "
            f"produce a valid signature over leaves whose origin is weaker "
            f"than the attestation claims. Pass minimum= to admit them "
            f"deliberately and state it in the attestation's scope."
        )


@dataclass(frozen=True)
class IngestionPolicy:
    """Bounds on what the receiver will accept.

    Defaults are deliberately finite. An OTLP endpoint with no payload cap is
    a memory-exhaustion vector, and a service whose purpose is to be relied on
    is a poor place to leave one open.
    """

    max_payload_bytes: int = 8 * 1024 * 1024
    max_spans_per_request: int = 10_000
    max_attribute_bytes: int = 64 * 1024
    token: str | None = None
    allow_unauthenticated: bool = False
    bind_host: str = "127.0.0.1"

    def validate(self) -> None:
        if self.token is None and not self.allow_unauthenticated:
            raise RuntimeError(
                "OTLP ingestion writes into the audit store, so it requires a "
                "token. Pass token=, or allow_unauthenticated=True to accept "
                "that anyone who can reach the port can write traces that will "
                "appear in a signed attestation."
            )
        if self.token is not None:
            check_token_length(self.token)
        if self.token is None and self.bind_host not in ("127.0.0.1", "::1", "localhost"):
            raise RuntimeError(
                f"refusing to bind {self.bind_host} with authentication waived: that "
                "accepts audit-store writes from anywhere on the network. "
                "Bind 127.0.0.1, or supply a token."
            )
        for name in ("max_payload_bytes", "max_spans_per_request", "max_attribute_bytes"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    def describe(self) -> dict[str, Any]:
        return {
            "max_payload_bytes": self.max_payload_bytes,
            "max_spans_per_request": self.max_spans_per_request,
            "max_attribute_bytes": self.max_attribute_bytes,
            "authenticated": self.token is not None,
            "bind_host": self.bind_host,
            "ingested_provenance": "ingested_otlp",
            "note": (
                "traces accepted here are marked ingested_otlp and are "
                "below the default attestation floor"
            ),
        }


@dataclass
class ObservabilitySnapshot:
    """What the service reports about itself.

    Separate from the metrics it computes ABOUT a system under audit. Mixing
    the two lets a service's own health be read as a finding about the agent
    it watches.
    """

    started_at: float = field(default_factory=time.time)
    requests: int = 0
    rejected: dict[str, int] = field(default_factory=dict)
    traces_ingested: int = 0
    spans_ingested: int = 0

    def reject(self, reason: str) -> None:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        up = time.time() - self.started_at
        total_rejected = sum(self.rejected.values())
        return {
            "uptime_seconds": round(up, 1),
            "requests": self.requests,
            "accepted": self.requests - total_rejected,
            "rejected": dict(self.rejected),
            "rejection_rate": (round(total_rejected / self.requests, 4) if self.requests else None),
            "traces_ingested": self.traces_ingested,
            "spans_ingested": self.spans_ingested,
            "scope": ("these are the SERVICE's own counters, not metrics about any audited system"),
        }


def _oversized_attribute(node: Any, limit: int) -> str | None:
    """The key of the first attribute whose value is larger than `limit`, at
    any level of an OTLP request: resource, scope, span, event or link."""
    if isinstance(node, dict):
        attributes = node.get("attributes")
        if isinstance(attributes, list):
            for a in attributes:
                value = json.dumps(a.get("value"), ensure_ascii=False)
                if len(value.encode("utf-8", "surrogatepass")) > limit:
                    return str(a.get("key"))
        children: Any = node.values()
    elif isinstance(node, list):
        children = node
    else:
        return None
    for child in children:
        found = _oversized_attribute(child, limit)
        if found is not None:
            return found
    return None


def secure_otlp_receiver(workspace: str, *, policy: IngestionPolicy, store: Any = None) -> Any:
    """An OTLPHttpReceiver with the policy enforced and provenance stamped.

    Wraps the existing receiver rather than replacing it: the OTLP parsing is
    already written and tested, and a second parser is a second place for a
    protocol bug to live. What this adds is the auth check, the size bounds,
    the provenance stamp on every accepted trace, and the counters.
    """
    policy.validate()
    from vidimus.receivers.otlp import OTLPHttpReceiver

    receiver = OTLPHttpReceiver(workspace=workspace, host=policy.bind_host, store=store)
    snapshot = ObservabilitySnapshot()

    try:
        from fastapi import Header, HTTPException, Request
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("secure_otlp_receiver needs vidimus-audit[otel]") from e

    app = receiver.app
    # Drop the permissive route and re-register a bounded one. The parsing
    # function is reused unchanged.
    app.router.routes = [r for r in app.router.routes if getattr(r, "path", None) != "/v1/traces"]

    def refusal(authorization: str | None) -> tuple[str, str] | None:
        """(reason, message) if this caller must be refused."""
        if policy.token is None:
            return None
        if not authorization or not authorization.lower().startswith("bearer "):
            return "missing_token", "missing bearer token"
        if not same_token(authorization.split(" ", 1)[1].strip(), policy.token):
            return "bad_token", "invalid token"
        return None

    @app.post("/v1/traces")
    async def receive(
        request: Request, authorization: str | None = Header(default=None)
    ) -> dict[str, Any]:
        snapshot.requests += 1
        if refused := refusal(authorization):
            snapshot.reject(refused[0])
            raise HTTPException(status_code=401, detail=refused[1])

        # Counted while reading: a limit applied to a body already in memory
        # does not protect the memory.
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > policy.max_payload_bytes:
                snapshot.reject("payload_too_large")
                raise HTTPException(
                    status_code=413, detail=f"payload exceeds {policy.max_payload_bytes} bytes"
                )
        try:
            payload = json.loads(bytes(body))
        except (ValueError, RecursionError) as exc:
            snapshot.reject("malformed_json")
            raise HTTPException(status_code=400, detail="malformed JSON") from exc

        from vidimus.receivers.otlp import otlp_request_to_vidimus_traces

        try:
            too_large = _oversized_attribute(payload, policy.max_attribute_bytes)
            traces = otlp_request_to_vidimus_traces(payload, workspace=workspace)
        except (AttributeError, KeyError, TypeError, ValueError, RecursionError) as exc:
            snapshot.reject("malformed_otlp")
            raise HTTPException(status_code=400, detail="not an OTLP trace request") from exc
        if too_large is not None:
            snapshot.reject("attribute_too_large")
            raise HTTPException(
                status_code=413,
                detail=f"an attribute exceeds {policy.max_attribute_bytes} bytes",
            )
        n_spans = sum(len(t.spans) for t in traces)
        if n_spans > policy.max_spans_per_request:
            snapshot.reject("too_many_spans")
            raise HTTPException(
                status_code=413, detail=f"{n_spans} spans exceeds {policy.max_spans_per_request}"
            )

        target = store if store is not None else receiver._store
        for t in traces:
            mark_provenance(
                t,
                "ingested_otlp",
                detail={"workspace": workspace, "authenticated": policy.token is not None},
            )
            target.add_trace(t)
        snapshot.traces_ingested += len(traces)
        snapshot.spans_ingested += n_spans
        return {"partialSuccess": {}, "stored": len(traces), "provenance": "ingested_otlp"}

    @app.get("/observability")
    def observability(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        if refused := refusal(authorization):
            raise HTTPException(status_code=401, detail=refused[1])
        return {"service": snapshot.to_dict(), "policy": policy.describe()}

    receiver.vidimus_snapshot = snapshot  # type: ignore[attr-defined]
    receiver.vidimus_policy = policy  # type: ignore[attr-defined]
    return receiver
