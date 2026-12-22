"""Key trust: validity windows, expiry, and revocation as distinct things.

Promoted from `spec-conformance-agentic/vidimus-svc/trust.py`, which was the
more complete of the two implementations -- it already checked that key_id is
the fingerprint of the public key it travels with, recanonicalised the payload
before comparing the content hash, and enforced a validity window. The library
had the primitives and no policy layer, so the sidecar wrote one.

WHAT THIS ADDS: EXPIRY AND REVOCATION ARE NOT THE SAME EVENT.

The promoted implementation had one mechanism for both -- a `valid_until`
timestamp -- and the file's own comment admitted the gap: revoking meant
"removing the key, or setting valid_until before the abuse". Those produce
different, wrong answers:

  Removing the key invalidates EVERYTHING it ever signed, including
  attestations issued years before a compromise. An audit trail that
  retroactively disowns its own correct records is not an audit trail.

  Moving valid_until backwards silently rewrites history: a verifier run
  before and after the change gets different answers about the same
  attestation, with nothing recording that the window moved.

So they are separate here:

  EXPIRY is scheduled end-of-life. A signature issued inside the window stays
  valid forever. This is the normal case and needs no incident.

  REVOCATION is an incident, with `revoked_at` and a reason. A signature
  issued BEFORE revoked_at remains valid -- the key was not compromised then,
  and the record it signed still stands. A signature issued at or after it
  does not. `compromised_from` exists for the case where the compromise is
  believed to predate its discovery; it is distinct from revoked_at so that
  the two dates are both on the record rather than one overwriting the other.

The distinction between integrity, provenance, completeness and correctness is
preserved throughout: a key being trusted says who signed, not that what they
signed is true, and `verify_attestation` returns findings rather than a
verdict on the content.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

__all__ = [
    "KeyStatus",
    "TrustedKey",
    "TrustedKeysError",
    "key_id_of",
    "key_status_at",
    "load_trusted_keys",
    "parse_time",
    "verify_signed_object",
]


class TrustedKeysError(ValueError):
    """The trusted-key list is malformed. Raised at load time, not at verify
    time: a verifier that starts with a broken trust list and discovers it on
    the first attestation reports a key problem as a signature problem."""


def parse_time(s: str) -> datetime:
    """Parse an RFC 3339 timestamp, normalising Z to +00:00.

    A naive timestamp is rejected rather than assumed to be UTC: a validity
    window compared against a local-time string is off by the offset, which is
    exactly the kind of error that passes every test run in one timezone.
    """
    if not isinstance(s, str):
        raise ValueError(f"timestamp must be a string, got {type(s).__name__}")
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(
            f"timestamp {s!r} has no timezone. A validity window compared "
            f"against a naive timestamp is wrong by the local offset, and the "
            f"error is invisible to a test suite that runs in one timezone.")
    return dt.astimezone(timezone.utc)


def key_id_of(public_key_hex: str) -> str:
    """The key's fingerprint: SHA-256 over its hex encoding.

    Checked against the key_id a document carries, because a document that
    names one key and ships another verifies against the one it ships.
    """
    return hashlib.sha256(public_key_hex.encode()).hexdigest()


@dataclass(frozen=True)
class KeyStatus:
    """What a key's standing was at one instant, and what follows."""
    key_id: str
    state: str                      # current | not_yet_valid | expired | revoked
    signature_acceptable: bool
    detail: str

    def to_dict(self) -> dict:
        return {"key_id": self.key_id, "state": self.state,
                "signature_acceptable": self.signature_acceptable,
                "detail": self.detail}


@dataclass(frozen=True)
class TrustedKey:
    key_id: str
    public_key: str | None = None
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    revoked_at: datetime | None = None
    compromised_from: datetime | None = None
    revocation_reason: str = ""
    raw: dict = field(default_factory=dict)


def load_trusted_keys(entries: list[dict]) -> list[TrustedKey]:
    """Validate and parse a trusted-key list.

    At most one key may be current (no valid_until and not revoked). Two
    current keys means a verifier cannot say which one should have signed, and
    an attacker holding either is indistinguishable from the operator.
    """
    keys: list[TrustedKey] = []
    seen: set[str] = set()
    for e in entries:
        kid = e.get("key_id")
        if not kid:
            raise TrustedKeysError("an entry has no key_id")
        if kid in seen:
            raise TrustedKeysError(
                f"key {kid} appears twice: a duplicate entry makes the "
                f"effective window whichever one is read first")
        seen.add(kid)
        pub = e.get("public_key")
        if pub and key_id_of(pub) != kid:
            raise TrustedKeysError(
                f"key {kid}: key_id is not the fingerprint of public_key")
        vf = parse_time(e["valid_from"]) if e.get("valid_from") else None
        vu = parse_time(e["valid_until"]) if e.get("valid_until") else None
        rv = parse_time(e["revoked_at"]) if e.get("revoked_at") else None
        cf = parse_time(e["compromised_from"]) if e.get("compromised_from") else None
        if vf and vu and vu < vf:
            raise TrustedKeysError(f"key {kid}: valid_until is before valid_from")
        if cf and rv and cf > rv:
            raise TrustedKeysError(
                f"key {kid}: compromised_from is after revoked_at, which "
                f"would mean the compromise began after it was acted on")
        if rv and not e.get("revocation_reason"):
            raise TrustedKeysError(
                f"key {kid}: revoked_at is set with no revocation_reason. A "
                f"revocation without a recorded reason cannot be audited, and "
                f"cannot be told apart from an expiry entered in the wrong "
                f"field.")
        keys.append(TrustedKey(key_id=kid, public_key=pub, valid_from=vf,
                               valid_until=vu, revoked_at=rv,
                               compromised_from=cf,
                               revocation_reason=e.get("revocation_reason", ""),
                               raw=dict(e)))

    current = [k for k in keys if k.valid_until is None and k.revoked_at is None]
    if len(current) > 1:
        raise TrustedKeysError(
            f"more than one current key ({[k.key_id for k in current]}): a "
            f"verifier cannot say which should have signed, and an attacker "
            f"holding either is indistinguishable from the operator. Retire "
            f"the old one first.")
    return keys


def key_status_at(key: TrustedKey, issued: datetime) -> KeyStatus:
    """The key's standing at the instant a document was issued.

    Revocation is evaluated against the EARLIEST of compromised_from and
    revoked_at: if the compromise is believed to predate its discovery, every
    signature from that point on is suspect, and taking the later date would
    accept signatures made with a key already in someone else's hands.
    """
    if key.valid_from and issued < key.valid_from:
        return KeyStatus(key.key_id, "not_yet_valid", False,
                         f"issued {issued.isoformat()} before the key became "
                         f"valid at {key.valid_from.isoformat()}")

    cutoff = min([d for d in (key.compromised_from, key.revoked_at) if d],
                 default=None)
    if cutoff and issued >= cutoff:
        which = ("compromised_from" if key.compromised_from == cutoff
                 else "revoked_at")
        return KeyStatus(
            key.key_id, "revoked", False,
            f"issued {issued.isoformat()} at or after {which} "
            f"{cutoff.isoformat()}"
            + (f" ({key.revocation_reason})" if key.revocation_reason else ""))

    if key.valid_until and issued > key.valid_until:
        return KeyStatus(key.key_id, "expired", False,
                         f"issued {issued.isoformat()} after the key expired "
                         f"at {key.valid_until.isoformat()}")

    if cutoff:
        return KeyStatus(
            key.key_id, "revoked", True,
            f"the key was revoked at {cutoff.isoformat()}, but this document "
            f"was issued before that, so its signature still stands. "
            f"Revocation is not retroactive: the key was not compromised when "
            f"this was signed."
            + (f" Reason: {key.revocation_reason}" if key.revocation_reason else ""))

    if key.valid_until:
        return KeyStatus(key.key_id, "expired", True,
                         f"the key expired at {key.valid_until.isoformat()}, "
                         f"after this document was issued; a signature made "
                         f"inside the window stays valid")

    return KeyStatus(key.key_id, "current", True, "key is current")


def verify_signed_object(obj: dict, payload: dict, trusted: list[TrustedKey], *,
                         verify_hex=None, public_key_from_hex=None,
                         canonicalize=None) -> dict:
    """Verify one signed document against the payload it should cover.

    Returns findings, never a verdict on the content. The four things this
    separates, because conflating them is the failure this project exists to
    prevent:

      integrity    the bytes are unmodified under the key they name
      provenance   that key is one the verifier trusts, at the time of issue
      completeness whether anything is missing -- NOT answered here
      correctness  whether the assessment is true -- NOT answered here, ever
    """
    if verify_hex is None:
        from vidimus.audit.signing import verify_hex
    if public_key_from_hex is None:
        from vidimus.audit.keys import public_key_from_hex
    if canonicalize is None:
        from vidimus.audit.canonical import canonicalize

    findings: list[str] = []
    try:
        pub = obj["public_key"]
        if key_id_of(pub) != obj["key_id"]:
            return {"integrity": False, "provenance": False,
                    "findings": ["key_id is not the fingerprint of public_key: "
                                 "the document names one key and ships "
                                 "another, and would verify against the one it "
                                 "ships"],
                    "key_status": None,
                    "attests": [], "does_not_attest": _DISCLAIMERS}
        digest = hashlib.sha256(canonicalize(payload)).hexdigest()
        if digest != obj["content_hash"]:
            findings.append("content hash does not match the signed payload "
                            "(content altered, or this is the answer to a "
                            "different request)")
        if not verify_hex(public_key_from_hex(pub), obj["signature"],
                          obj["content_hash"].encode()):
            findings.append("Ed25519 signature does not verify")
        issued = parse_time(obj["issued_at"])
    except (KeyError, ValueError) as e:
        return {"integrity": False, "provenance": False,
                "findings": [f"malformed signed object: {e}"],
                "key_status": None,
                "attests": [], "does_not_attest": _DISCLAIMERS}

    integrity = not findings
    entry = next((k for k in trusted if k.key_id == obj["key_id"]), None)
    if entry is None:
        status = None
        findings.append(f"signing key {obj['key_id']} is not in the trusted "
                        f"list")
        provenance = False
    else:
        status = key_status_at(entry, issued)
        if not status.signature_acceptable:
            findings.append(f"key {status.key_id} is {status.state}: "
                            f"{status.detail}")
        provenance = status.signature_acceptable

    return {
        "integrity": integrity,
        "provenance": provenance,
        "findings": findings,
        "key_status": status.to_dict() if status else None,
        "attests": ([] if findings else [
            "the bytes are unmodified under the key named in the document",
            "that key was trusted at the time the document was issued",
        ]),
        "does_not_attest": _DISCLAIMERS,
    }


_DISCLAIMERS = [
    "that the assessment inside is factually correct",
    "that the set of documents is complete -- see the run manifest",
    "that the document belongs to the run, tenant or specification a reader "
    "assumes; that binding is checked by the manifest, not by a signature",
]
