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

  EXPIRY is scheduled end-of-life. A signature PROVEN to predate it stays
  valid. This is the normal case and needs no incident.

  REVOCATION is an incident, with `revoked_at` and a reason. A signature
  PROVEN to predate revoked_at remains valid -- the key was not compromised then,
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
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, TypeGuard

__all__ = [
    "KeyStatus",
    "TimeProof",
    "TimestampVerifier",
    "TrustedKey",
    "TrustedKeysError",
    "VerifiedTimeProof",
    "declared_only",
    "is_verified",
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


_RFC3339 = re.compile(
    r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:\d{2})?", re.ASCII
)


def parse_time(s: str) -> datetime:
    """Parse an RFC 3339 timestamp, normalising Z to +00:00.

    The format is matched first because `datetime.fromisoformat` accepts a
    different set of strings on Python 3.10 and 3.11: one document would then
    be valid for one verifier and malformed for another.

    A naive timestamp is rejected rather than assumed to be UTC: a validity
    window compared against a local-time string is off by the offset, which is
    exactly the kind of error that passes every test run in one timezone.
    """
    if not isinstance(s, str):
        raise ValueError(f"timestamp must be a string, got {type(s).__name__}")
    m = _RFC3339.fullmatch(s)
    if m is None:
        raise ValueError(f"timestamp {s!r} is not RFC 3339, e.g. 2026-01-31T09:30:00Z")
    body, fraction, zone = m.groups()
    if zone is None:
        raise ValueError(
            f"timestamp {s!r} has no timezone. A validity window compared "
            f"against a naive timestamp is wrong by the local offset, and the "
            f"error is invisible to a test suite that runs in one timezone."
        )
    dt = datetime.fromisoformat(
        f"{body}.{(fraction or '0')[:6]:0<6}{'+00:00' if zone == 'Z' else zone}"
    )
    return dt.astimezone(timezone.utc)


def key_id_of(public_key_hex: str) -> str:
    """The key's fingerprint: SHA-256 over the 32 raw bytes of the public key.

    The same rule as `vidimus.audit.keys`, attestations, manifests and the
    independent verifier. An earlier version hashed the hex TEXT, so it
    refused every key the library itself generates. Raises ValueError if the
    argument is not hexadecimal.

    Checked against the key_id a document carries, because a document that
    names one key and ships another verifies against the one it ships.
    """
    return hashlib.sha256(bytes.fromhex(public_key_hex)).hexdigest()


_VERIFIER_TOKEN = object()


@dataclass(frozen=True)
class TimeProof:
    """A CLAIM about when a document existed. Not evidence until verified.

    `issued_at` IS NOT THIS. It is a field the signer wrote, inside the
    payload the signer signed. An attacker holding a stolen key signs a
    document with any issued_at they like, including one before the
    revocation, and the signature verifies -- so treating issued_at as proof
    of time makes "revocation is not retroactive" into a forgery window.

    A proof has to come from a party that does not hold the signing key:

      rfc3161       a timestamp authority countersigned the document hash
      transparency  the hash was entered in an append-only log whose
                    inclusion proof a verifier can check
      anchor        the hash is committed on a public ledger (see OnchainAnchor)
      attested_log  an external log this operator attests to, with its own
                    key and its own trust list

    `covers_hash` IS REQUIRED. A proof names which content it is about. Without
    it a caller can hand over a genuine timestamp token for a DIFFERENT
    document and have it accepted here -- the token verifies, the signature
    verifies, and nothing ever checks that the two concern the same bytes.
    key_status_at refuses a proof whose covers_hash is not the content hash
    under examination.

    THIS CLASS IS NEVER TRUSTED. It carries no `verified` flag, because a
    caller that can set one has not proved anything: it has asserted. Only
    `VerifiedTimeProof`, which a TimestampVerifier alone can construct, counts
    as evidence.
    """

    source: str  # rfc3161 | transparency | anchor | attested_log
    proven_at: datetime
    covers_hash: str  # the content hash this proof is about
    reference: str = ""  # token, log index, tx id -- whatever identifies it
    detail: str = ""

    #: Always False on a claim. Present so that callers reading `.verified`
    #: get the safe answer rather than an AttributeError that might be caught
    #: and ignored.
    verified: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if not self.covers_hash:
            raise ValueError(
                "a time proof must name the content hash it covers, or a "
                "genuine token for a different document would be accepted for "
                "this one"
            )
        if self.proven_at.tzinfo is None:
            raise ValueError("proven_at must carry a timezone")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "proven_at": self.proven_at.isoformat(),
            "covers_hash": self.covers_hash,
            "reference": self.reference,
            "verified": False,  # a constant: the attribute can be overwritten
            "detail": self.detail,
        }


@dataclass(frozen=True)
class VerifiedTimeProof(TimeProof):
    """A proof a TimestampVerifier has actually checked.

    Constructing one requires the module-private token a verifier passes, so a
    caller cannot promote its own claim by instantiating this class. That is
    the whole point: `verified=True` supplied from outside is an assertion,
    and an assertion is what the signer already made with issued_at.
    """

    _token: object = None

    verified: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self._token is not _VERIFIER_TOKEN:
            raise ValueError(
                "VerifiedTimeProof cannot be constructed directly. A proof is "
                "verified by a TimestampVerifier, which passes the token; a "
                "caller that can set verified=True has asserted, not proved, "
                "and the signer already asserted the time with issued_at."
            )

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["verified"] = True
        return d


def is_verified(proof: TimeProof | None) -> TypeGuard[VerifiedTimeProof]:
    """Was this proof produced by a TimestampVerifier?

    Decided by the type and its token, never by the `verified` attribute:
    `object.__setattr__` can overwrite that on a mere claim. Code running in
    this process can still reach the token; nothing in Python prevents it.
    """
    return isinstance(proof, VerifiedTimeProof) and proof._token is _VERIFIER_TOKEN


class TimestampVerifier:
    """Interface for checking a TimeProof. No implementation ships here.

    Deliberately not implemented: RFC 3161 needs a timestamp authority, a
    transparency log needs a log service, and an anchor needs a chain client.
    Each is a paid or networked dependency, and shipping a stub that returned
    True would be worse than shipping nothing -- a verifier would believe it
    had checked something.

    An implementation must answer: does `reference` prove that the document
    hash existed at `proven_at`, under a trust root this verifier accepts?
    """

    def verify(self, proof: TimeProof, content_hash: str) -> VerifiedTimeProof:
        raise NotImplementedError(
            "no timestamp verifier is configured. Pass one that checks the "
            "proof against its own trust root; this library ships no "
            "implementation, because a stub returning True would make a "
            "verifier believe it had checked something."
        )

    @staticmethod
    def _accept(proof: TimeProof, *, detail: str = "") -> VerifiedTimeProof:
        """For an implementation to call once it HAS checked the proof.

        The only route to a VerifiedTimeProof. An implementation that calls
        this without checking is lying, and no type system prevents that --
        but it has to write the lie down in its own code rather than receive
        it from a caller.
        """
        return VerifiedTimeProof(
            source=proof.source,
            proven_at=proof.proven_at,
            covers_hash=proof.covers_hash,
            reference=proof.reference,
            detail=detail or proof.detail,
            _token=_VERIFIER_TOKEN,
        )


def declared_only(issued_at: datetime) -> None:
    """There is no time proof: the only date is the one the signer declared.

    Returns None rather than a TimeProof, so that nothing downstream can
    mistake a declaration for evidence. Present as a named function because
    `None` in a call site reads as "not supplied yet" and this is "there is
    none, deliberately".
    """
    return None


@dataclass(frozen=True)
class KeyStatus:
    """What a key's standing was at one instant, and what follows."""

    key_id: str
    state: str  # current | not_yet_valid | expired | revoked
    signature_acceptable: bool
    detail: str
    #: Where the instant being judged came from. "declared" means the signer
    #: said so and nothing checked it.
    time_basis: str = "declared"
    time_proof: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key_id": self.key_id,
            "state": self.state,
            "signature_acceptable": self.signature_acceptable,
            "detail": self.detail,
            "time_basis": self.time_basis,
            "time_proof": self.time_proof,
        }


@dataclass(frozen=True)
class TrustedKey:
    key_id: str
    public_key: str | None = None
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    revoked_at: datetime | None = None
    compromised_from: datetime | None = None
    revocation_reason: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


def load_trusted_keys(entries: list[dict[str, Any]]) -> list[TrustedKey]:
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
                f"effective window whichever one is read first"
            )
        seen.add(kid)
        pub = e.get("public_key")
        try:
            matches = not pub or key_id_of(pub) == kid
        except ValueError:
            raise TrustedKeysError(f"key {kid}: public_key is not hexadecimal") from None
        if not matches:
            raise TrustedKeysError(f"key {kid}: key_id is not the fingerprint of public_key")
        vf = parse_time(e["valid_from"]) if e.get("valid_from") else None
        vu = parse_time(e["valid_until"]) if e.get("valid_until") else None
        rv = parse_time(e["revoked_at"]) if e.get("revoked_at") else None
        cf = parse_time(e["compromised_from"]) if e.get("compromised_from") else None
        if vf and vu and vu < vf:
            raise TrustedKeysError(f"key {kid}: valid_until is before valid_from")
        if cf and rv and cf > rv:
            raise TrustedKeysError(
                f"key {kid}: compromised_from is after revoked_at, which "
                f"would mean the compromise began after it was acted on"
            )
        if rv and not e.get("revocation_reason"):
            raise TrustedKeysError(
                f"key {kid}: revoked_at is set with no revocation_reason. A "
                f"revocation without a recorded reason cannot be audited, and "
                f"cannot be told apart from an expiry entered in the wrong "
                f"field."
            )
        keys.append(
            TrustedKey(
                key_id=kid,
                public_key=pub,
                valid_from=vf,
                valid_until=vu,
                revoked_at=rv,
                compromised_from=cf,
                revocation_reason=e.get("revocation_reason", ""),
                raw=dict(e),
            )
        )

    current = [k for k in keys if k.valid_until is None and k.revoked_at is None]
    if len(current) > 1:
        raise TrustedKeysError(
            f"more than one current key ({[k.key_id for k in current]}): a "
            f"verifier cannot say which should have signed, and an attacker "
            f"holding either is indistinguishable from the operator. Retire "
            f"the old one first."
        )
    return keys


def key_status_at(
    key: TrustedKey,
    issued: datetime,
    *,
    time_proof: TimeProof | None = None,
    content_hash: str | None = None,
) -> KeyStatus:
    """The key's standing at the instant a document claims to be from.

    `issued` IS A CLAIM unless `time_proof` says otherwise. It is a field the
    signer wrote inside the payload the signer signed, so an attacker holding
    a stolen key can set it to any value, including one before the revocation.

    THE CONSEQUENCE. "A signature issued before the cutoff still stands" is
    sound only when the issue time is PROVEN. With a declared date alone it is
    a forgery window: anyone holding the key backdates and is accepted.

    THIS APPLIES TO EXPIRY TOO. An earlier version of this function accepted a
    declared pre-expiry date on the grounds that "no adversary benefits from
    lying about it". That was wrong. An expired key is frequently LESS
    protected than a live one -- retired from an HSM, archived to a backup,
    dropped from rotation -- so whoever obtains it afterwards can sign today
    and declare a date inside the old window. Expiry and revocation now get
    the same treatment: a pre-cutoff claim needs a verified proof.

    A proof must also be BOUND to the content under examination. Pass
    content_hash; a proof whose covers_hash differs is refused, because a
    genuine timestamp token for another document would otherwise be accepted
    for this one.

    Revocation is evaluated against the EARLIEST of compromised_from and
    revoked_at: if the compromise is believed to predate its discovery, every
    signature from that point on is suspect, and taking the later date would
    accept signatures made with a key already in someone else's hands.
    """
    basis = "declared"
    proof_d = None
    bind_failure = None
    if time_proof is not None:
        proof_d = time_proof.to_dict()
        basis = f"{time_proof.source}:{'verified' if is_verified(time_proof) else 'unverified'}"
        if content_hash is None:
            bind_failure = (
                "a time proof was supplied without the content hash to bind it "
                "to. Pass content_hash= so the proof can be checked against "
                "the document under examination"
            )
        elif time_proof.covers_hash != content_hash:
            bind_failure = (
                f"the proof covers {time_proof.covers_hash[:16]}... but this "
                f"document hashes to {content_hash[:16]}...: a genuine "
                f"timestamp for a DIFFERENT document"
            )
        if bind_failure:
            basis += ":unbound"
    if key.valid_from and issued < key.valid_from:
        return KeyStatus(
            key.key_id,
            "not_yet_valid",
            False,
            f"issued {issued.isoformat()} before the key became "
            f"valid at {key.valid_from.isoformat()}",
            basis,
            proof_d,
        )

    cutoff = min([d for d in (key.compromised_from, key.revoked_at) if d], default=None)
    if cutoff and issued >= cutoff:
        which = "compromised_from" if key.compromised_from == cutoff else "revoked_at"
        return KeyStatus(
            key.key_id,
            "revoked",
            False,
            f"issued {issued.isoformat()} at or after {which} "
            f"{cutoff.isoformat()}"
            + (f" ({key.revocation_reason})" if key.revocation_reason else ""),
            basis,
            proof_d,
        )

    if key.valid_until and issued > key.valid_until:
        return KeyStatus(
            key.key_id,
            "expired",
            False,
            f"issued {issued.isoformat()} after the key expired at {key.valid_until.isoformat()}",
            basis,
            proof_d,
        )

    # Both cutoffs are treated alike from here: a claim that a document
    # predates a key's end -- whether that end was an incident or a schedule --
    # needs evidence from outside the signer.
    end = min([d for d in (cutoff, key.valid_until) if d], default=None)
    if end:
        ended_by = "revoked" if (cutoff and end == cutoff) else "expired"
        # Written as an explicit narrowing rather than through a boolean:
        # `time_proof` is used unguarded after this block, and a type checker
        # cannot see that through an intermediate flag.
        if time_proof is None or bind_failure is not None or not is_verified(time_proof):
            why = (
                "no time proof was supplied"
                if time_proof is None
                else bind_failure
                if bind_failure
                else f"the {time_proof.source} proof was not verified by this verifier"
            )
            return KeyStatus(
                key.key_id,
                ended_by,
                False,
                f"key {key.key_id} {ended_by} at {end.isoformat()} and the "
                f"document declares {issued.isoformat()}, which is earlier -- "
                f"but {why}. issued_at is written by the signer, inside the "
                f"payload the signer signed, so whoever holds the key can set "
                f"it to any value; an expired key is often LESS protected than "
                f"a live one, so this applies to expiry as much as to "
                f"revocation. Supply an RFC 3161 token, a transparency-log "
                f"inclusion proof or a ledger anchor, bound to this content "
                f"hash, to establish the time independently."
                + (
                    f" Revocation reason: {key.revocation_reason}"
                    if ended_by == "revoked" and key.revocation_reason
                    else ""
                ),
                basis,
                proof_d,
            )
        if time_proof.proven_at >= end:
            return KeyStatus(
                key.key_id,
                ended_by,
                False,
                f"the time proof places this at "
                f"{time_proof.proven_at.isoformat()}, at or after the "
                f"{ended_by} cutoff {end.isoformat()}",
                basis,
                proof_d,
            )
        return KeyStatus(
            key.key_id,
            ended_by,
            True,
            f"the key {ended_by} at {end.isoformat()}; a verified "
            f"{time_proof.source} proof bound to this content places the "
            f"document at {time_proof.proven_at.isoformat()}, before the "
            f"cutoff, so its signature stands."
            + (
                f" Revocation reason: {key.revocation_reason}"
                if ended_by == "revoked" and key.revocation_reason
                else ""
            ),
            basis,
            proof_d,
        )

    return KeyStatus(key.key_id, "current", True, "key is current", basis, proof_d)


def verify_signed_object(
    obj: dict[str, Any],
    payload: dict[str, Any],
    trusted: list[TrustedKey],
    *,
    time_proof: TimeProof | None = None,
    verify_hex: Callable[..., bool] | None = None,
    public_key_from_hex: Callable[..., Any] | None = None,
    canonicalize: Callable[..., bytes] | None = None,
) -> dict[str, Any]:
    """Verify one signed document against the payload it should cover.

    Returns findings, never a verdict on the content. The four things this
    separates, because conflating them is the failure this project exists to
    prevent:

      integrity    the bytes are unmodified under the key they name
      provenance   that key is one the verifier trusts, at the time of issue
      completeness whether anything is missing -- NOT answered here
      correctness  whether the assessment is true -- NOT answered here, ever
    """
    # Bound to non-optional locals rather than rebound by a shadowing import:
    # the import form works at runtime but leaves the names optional to a type
    # checker, which then cannot tell these calls from calls on None.
    if verify_hex is None:
        from vidimus.audit.signing import verify_hex as _default_verify_hex

        _verify_hex = _default_verify_hex
    else:
        _verify_hex = verify_hex
    if public_key_from_hex is None:
        from vidimus.audit.keys import public_key_from_hex as _default_pub

        _public_key_from_hex = _default_pub
    else:
        _public_key_from_hex = public_key_from_hex
    if canonicalize is None:
        from vidimus.audit.canonical import canonicalize as _default_canon

        _canonicalize = _default_canon
    else:
        _canonicalize = canonicalize

    findings: list[str] = []
    try:
        pub = obj["public_key"]
        if key_id_of(pub) != obj["key_id"]:
            return {
                "integrity": False,
                "provenance": False,
                "findings": [
                    "key_id is not the fingerprint of public_key: "
                    "the document names one key and ships "
                    "another, and would verify against the one it "
                    "ships"
                ],
                "key_status": None,
                "attests": [],
                "does_not_attest": _DISCLAIMERS,
            }
        digest = hashlib.sha256(_canonicalize(payload)).hexdigest()
        if digest != obj["content_hash"]:
            findings.append(
                "content hash does not match the signed payload "
                "(content altered, or this is the answer to a "
                "different request)"
            )
        if not _verify_hex(
            _public_key_from_hex(pub), obj["signature"], obj["content_hash"].encode()
        ):
            findings.append("Ed25519 signature does not verify")
        issued = parse_time(obj["issued_at"])
    except (KeyError, ValueError) as e:
        return {
            "integrity": False,
            "provenance": False,
            "findings": [f"malformed signed object: {e}"],
            "key_status": None,
            "attests": [],
            "does_not_attest": _DISCLAIMERS,
        }

    integrity = not findings
    entry = next((k for k in trusted if k.key_id == obj["key_id"]), None)
    if entry is None:
        status = None
        findings.append(f"signing key {obj['key_id']} is not in the trusted list")
        provenance = False
    else:
        status = key_status_at(
            entry, issued, time_proof=time_proof, content_hash=obj.get("content_hash")
        )
        if not status.signature_acceptable:
            findings.append(f"key {status.key_id} is {status.state}: {status.detail}")
        provenance = status.signature_acceptable

    return {
        "integrity": integrity,
        "provenance": provenance,
        "findings": findings,
        "key_status": status.to_dict() if status else None,
        "time_basis": status.time_basis if status else "declared",
        "attests": (
            []
            if findings
            else [
                "the bytes are unmodified under the key named in the document",
                "that key was trusted at the time the document was issued"
                + (
                    ""
                    if is_verified(time_proof)
                    else ", on the issue time the signer DECLARED -- no independent "
                    "time proof was checked"
                ),
            ]
        ),
        "does_not_attest": _DISCLAIMERS,
    }


_DISCLAIMERS = [
    "WHEN it was signed, unless a verified time proof accompanies it: "
    "issued_at is written by the signer inside the payload the signer signed",
    "that the assessment inside is factually correct",
    "that the set of documents is complete -- see the run manifest",
    "that the document belongs to the run, tenant or specification a reader "
    "assumes; that binding is checked by the manifest, not by a signature",
]
