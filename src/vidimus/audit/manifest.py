"""Dual-manifest run accounting: what was expected, and what was produced.

Why two manifests
-----------------
A Merkle root proves that *a given set* of leaves hashes to a value. It cannot
prove the set is the right set, or the whole set. A manifest derived from the
verdicts a run produced is circular: it can only say "the verdicts I have are
the verdicts I have". If extraction silently dropped an item, or a worker died
mid-run, root and manifest would both verify over the truncated set and the
run would be reported complete.

So completeness is defined against an expectation that is fixed, signed and
closed *before* assessment begins:

    ExpectedManifest    signed by the extraction stage, before the first
                        assessor call. Commits to the ids, their order, and
                        a digest binding each id to its item's text.

    CompletionManifest  signed after the run. References the expected
                        manifest by hash and reports what actually happened.

`reconcile()` then runs the checks named in `CHECKS` and reports each one
separately. An input that was not supplied gives a check that is "not_checked",
which never counts as passed.

Four questions, four answers
----------------------------
They are easy to confuse, so the report keeps them apart:

    signatures       are the bytes unmodified, under the key each one names?
    signer_trust     is that key one the verifier accepts?
    evidence_complete  do all the checks hold: is every item accounted for?
    execution        did the run declare that it succeeded? A failed run can
                     have complete evidence, and is still a failed run.

Time
----
`issued_at`, `started_at` and `completed_at` are written by whoever signs.
Checking their order catches mistakes and careless forgeries, nothing more: a
signer can write any date. `commitment_time` says whether the date of the
commitment is only declared or backed by a verified time proof.

What this cannot establish
--------------------------
That no assessment took place before the commitment. A time proof shows that
the expected manifest existed at an instant; when assessment really began is
still the signer's word.

That the extractor found every item in the source document. That is a recall
question about extraction, answerable only by evaluation against a
human-labelled set. Cryptography bounds the accounting, not the judgement.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import pairwise
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from vidimus.audit.canonical import canonicalize
from vidimus.audit.keys import KeyPair, public_key_from_hex
from vidimus.audit.signing import sign_hex, verify_hex
from vidimus.audit.trust import TimeProof, TrustedKey, is_verified, key_status_at, parse_time

EXPECTED_SCHEMA: Final[Literal["vidimus.run-manifest.expected.v1"]] = (
    "vidimus.run-manifest.expected.v1"
)
COMPLETION_SCHEMA: Final[Literal["vidimus.run-manifest.completion.v1"]] = (
    "vidimus.run-manifest.completion.v1"
)

#: Fields that MUST be identical in both manifests. A completion manifest that
#: disagrees with its expected manifest on any of these describes a different
#: run, tenant, document or specification, however well it verifies on its own.
BINDING_FIELDS: tuple[str, ...] = (
    "run_id",
    "org_id_sha256",
    "source_document_sha256",
    "spec_id",
    "spec_version",
    "spec_release",
)


#: The only Merkle layout a recomputed root can be compared under.
MERKLE_SCHEME: Final = "rfc6962-v1"

#: What a completion manifest may declare. Only "complete" is a success.
EXECUTION_STATUSES: Final = ("complete", "partial", "failed")

#: The names of the checks, in the order reconcile() reports them.
CHECKS: Final = (
    "signatures",
    "signer_trust",
    "manifest_binding",
    "chronology",
    "cardinality",
    "counters",
    "no_omissions",
    "no_surplus",
    "no_duplicates",
    "identifier_integrity",
    "ordering",
    "set_integrity",
)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def expected_digest(items: Sequence[tuple[str, str]]) -> str:
    """Digest over the ordered (item_id, item_text_sha256) pairs.

    Binding the id to its text is what stops an item being substituted under
    a kept id: the id list alone would still match.
    """
    return sha256_hex(canonicalize([[i, h] for i, h in items]))


class _Signed(BaseModel):
    # An unknown field would be dropped on loading, hence not covered by the
    # signature check, while other readers of the same JSON would still see it.
    model_config = ConfigDict(extra="forbid")

    key_id: str | None = None
    issued_at: str | None = None
    content_hash: str | None = None
    signature: str | None = None
    public_key: str | None = None

    def signable(self) -> dict[str, Any]:
        """The payload the signature covers: every field except the signature block."""
        skip = {"key_id", "issued_at", "content_hash", "signature", "public_key"}
        body = {k: v for k, v in self.model_dump().items() if k not in skip}
        # key_id and issued_at ARE signed (key rotation windows depend on them)
        body["key_id"] = self.key_id
        body["issued_at"] = self.issued_at
        return body

    def is_signed(self) -> bool:
        return bool(self.signature and self.content_hash and self.key_id)


class ExpectedManifest(_Signed):
    """What the run is committed to covering. Signed before assessment."""

    schema_version: Literal["vidimus.run-manifest.expected.v1"] = EXPECTED_SCHEMA
    run_id: str
    org_id_sha256: str
    source_document_sha256: str
    extractor_version: str
    extractor_config_sha256: str
    spec_id: str
    spec_version: str
    spec_release: str
    expected_count: int = Field(ge=0)
    expected_ids: list[str]
    expected_digest: str
    created_at: str = Field(default_factory=_utcnow)


class CompletionManifest(_Signed):
    """What the run produced. Signed after assessment; references the expectation."""

    schema_version: Literal["vidimus.run-manifest.completion.v1"] = COMPLETION_SCHEMA
    expected_manifest_sha256: str
    run_id: str
    org_id_sha256: str
    source_document_sha256: str
    spec_id: str
    spec_version: str
    spec_release: str
    verdict_ids: list[str]
    #: Verdicts produced: len(verdict_ids).
    verdict_count: int = Field(ge=0)
    #: Items committed to BEFORE assessment: the expected manifest's
    #: expected_count, not the number of verdicts produced.
    committed_count: int = Field(ge=0)
    #: How many of the verdicts are abstentions. An abstention is a verdict:
    #: it is listed in verdict_ids and counted in verdict_count.
    abstention_count: int = Field(ge=0)
    merkle_root: str
    merkle_scheme: str = MERKLE_SCHEME
    calibration_version: str
    model_ids: dict[str, str] = Field(default_factory=dict)
    guard_config: dict[str, str] = Field(default_factory=dict)
    started_at: str
    completed_at: str
    status: str  # one of EXECUTION_STATUSES; anything else is reported as not succeeded


# --------------------------------------------------------------------------
# Building and signing
# --------------------------------------------------------------------------
def build_expected(
    *,
    run_id: str,
    org_id_sha256: str,
    source_document_sha256: str,
    extractor_version: str,
    extractor_config_sha256: str,
    spec_id: str,
    spec_version: str,
    spec_release: str,
    items: Sequence[tuple[str, str]],
) -> ExpectedManifest:
    """`items` is the ordered sequence of (item_id, item_text_sha256)."""
    ids = [i for i, _ in items]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"expected ids must be unique; duplicates: {dupes}")
    return ExpectedManifest(
        run_id=run_id,
        org_id_sha256=org_id_sha256,
        source_document_sha256=source_document_sha256,
        extractor_version=extractor_version,
        extractor_config_sha256=extractor_config_sha256,
        spec_id=spec_id,
        spec_version=spec_version,
        spec_release=spec_release,
        expected_count=len(ids),
        expected_ids=list(ids),
        expected_digest=expected_digest(items),
    )


def manifest_sha256(m: _Signed) -> str:
    """Hash of the whole signed manifest, used to reference it from elsewhere."""
    if not m.is_signed():
        raise ValueError("manifest must be signed before it can be referenced by hash")
    return sha256_hex(canonicalize(m.model_dump()))


def sign_manifest(m: _Signed, keypair: KeyPair, *, issued_at: str | None = None) -> _Signed:
    """Sign in place and return the manifest."""
    m.key_id = keypair.fingerprint
    m.issued_at = issued_at or _utcnow()
    m.content_hash = sha256_hex(canonicalize(m.signable()))
    m.signature = sign_hex(keypair.private_key, m.content_hash.encode())
    m.public_key = keypair.public_key_hex
    return m


def verify_manifest(m: _Signed) -> tuple[bool, list[str]]:
    """Integrity only: the hash recomputes and the signature verifies.

    It says nothing about whose key it is. See `signer_trust` in reconcile().
    """
    issues: list[str] = []
    if not m.is_signed():
        return False, ["manifest is not signed"]
    recomputed = sha256_hex(canonicalize(m.signable()))
    if recomputed != m.content_hash:
        issues.append("content_hash does not match the manifest body")
    try:
        pub = public_key_from_hex(m.public_key or "")
        if not verify_hex(pub, m.signature or "", (m.content_hash or "").encode()):
            issues.append("Ed25519 signature does not verify")
        if sha256_hex(bytes.fromhex(m.public_key or "")) != m.key_id:
            issues.append("key_id is not the fingerprint of public_key")
    except Exception as exc:  # malformed key material
        issues.append(f"public key unusable: {type(exc).__name__}")
    return not issues, issues


def check_binding(exp: ExpectedManifest, comp: CompletionManifest) -> list[str]:
    """Semantic binding: both manifests must describe the same run.

    The cryptographic half of the binding is `expected_manifest_sha256`; this
    is the semantic half. Both are required: a completion manifest could carry
    the right hash and still disagree on the tenant if the fields were copied
    carelessly, and matching fields prove nothing if the hash points elsewhere.
    """
    issues = []
    for f in BINDING_FIELDS:
        a, b = getattr(exp, f), getattr(comp, f)
        if a != b:
            issues.append(f"binding field {f!r} differs: expected {a!r}, completion {b!r}")
    return issues


def check_counters(
    expected: ExpectedManifest,
    completion: CompletionManifest,
    *,
    abstained_ids: Iterable[str] | None = None,
) -> list[str]:
    """Do the declared counters agree with the two manifests and the abstentions?

    A signer can call this before signing: a completion whose counters are
    wrong should not be signed in the first place. `abstained_ids` are the
    items whose verdict is an abstention, taken from the verdicts themselves.
    """
    issues = []
    if completion.committed_count != expected.expected_count:
        issues.append(
            f"committed_count is {completion.committed_count}, but the expected manifest "
            f"commits to {expected.expected_count}"
        )
    if completion.abstention_count > completion.verdict_count:
        issues.append(
            f"abstention_count {completion.abstention_count} exceeds "
            f"verdict_count {completion.verdict_count}"
        )
    if abstained_ids is not None:
        abstained = list(abstained_ids)
        if len(set(abstained)) != len(abstained):
            issues.append("an item is listed as an abstention more than once")
        if len(set(abstained)) != completion.abstention_count:
            issues.append(
                f"abstention_count is {completion.abstention_count}, but the verdicts hold "
                f"{len(set(abstained))}"
            )
        if unknown := sorted(set(abstained) - set(completion.verdict_ids)):
            issues.append(f"abstentions without a verdict: {unknown}")
    return issues


# --------------------------------------------------------------------------
# Reconciliation
# --------------------------------------------------------------------------
@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""
    ids: list[str] = field(default_factory=list)
    #: False when an input was missing. Such a check has not passed.
    checked: bool = True

    @property
    def outcome(self) -> Literal["passed", "failed", "not_checked"]:
        if not self.checked:
            return "not_checked"
        return "passed" if self.passed else "failed"


@dataclass(frozen=True)
class Execution:
    """How the run says it ended. Declared by the signer, never verified."""

    status: str

    @property
    def succeeded(self) -> bool:
        return self.status == "complete"

    def as_dict(self) -> dict[str, Any]:
        known = self.status in EXECUTION_STATUSES
        return {
            "status": self.status,
            "succeeded": self.succeeded,
            "detail": "declared by the signer of the completion manifest"
            + ("" if known else f"; not one of {', '.join(EXECUTION_STATUSES)}"),
        }


@dataclass(frozen=True)
class CommitmentTime:
    """What supports the date of the expected manifest."""

    #: "declared": the signer's word. "verified": a time proof bound to this
    #: manifest was checked by a TimestampVerifier. "rejected": a proof was
    #: supplied and does not count.
    basis: Literal["declared", "verified", "rejected"]
    issued_at: str | None
    proven_at: str | None = None
    source: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "basis": self.basis,
            "issued_at": self.issued_at,
            "proven_at": self.proven_at,
            "source": self.source,
        }


@dataclass
class ReconciliationReport:
    checks: list[Check]
    execution: Execution
    commitment_time: CommitmentTime

    @property
    def evidence_complete(self) -> bool:
        """Every check ran and passed. Says nothing about how the run ended."""
        return all(c.passed and c.checked for c in self.checks)

    @property
    def complete(self) -> bool:
        """Complete evidence of a run that declares success. Both are needed."""
        return self.evidence_complete and self.execution.succeeded

    @property
    def failed(self) -> list[Check]:
        """Checks that did not pass, including those that could not run."""
        return [c for c in self.checks if not (c.passed and c.checked)]

    def as_dict(self) -> dict[str, Any]:
        return {
            "complete": self.complete,
            "evidence_complete": self.evidence_complete,
            "execution": self.execution.as_dict(),
            "commitment_time": self.commitment_time.as_dict(),
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "outcome": c.outcome,
                    "detail": c.detail,
                    "ids": c.ids,
                }
                for c in self.checks
            ],
            "note": (
                "Complete evidence means the run accounted for every item the "
                "extractor committed to. It is not evidence "
                "that any verdict is factually correct, nor that the extractor "
                "found every item in the source document. "
                + (
                    "The commitment is shown to have existed at the proven time; when "
                    "assessment began is declared by the signer."
                    if self.commitment_time.basis == "verified"
                    else "That the commitment came before the assessment rests on dates "
                    "the signer declared, not on a proof of time."
                )
            ),
        }


def _signer_trust(
    manifests: Sequence[tuple[str, _Signed, TimeProof | None]],
    trusted_key_ids: Iterable[str] | None,
    trusted_keys: Iterable[TrustedKey] | None,
) -> Check:
    if trusted_key_ids is None and trusted_keys is None:
        return Check(
            "signer_trust",
            False,
            "not checked: no trusted keys supplied. A valid signature shows that the "
            "content is unmodified, not who signed it",
            checked=False,
        )
    issues = []
    if trusted_keys is not None:
        by_id = {k.key_id: k for k in trusted_keys}
        for label, m, proof in manifests:
            key = by_id.get(m.key_id or "")
            if key is None:
                issues.append(f"{label}: signer {m.key_id} is not a trusted key")
                continue
            try:
                issued = parse_time(m.issued_at or "")
            except ValueError as exc:
                issues.append(f"{label}: {exc}")
                continue
            status = key_status_at(key, issued, time_proof=proof, content_hash=m.content_hash)
            if not status.signature_acceptable:
                issues.append(f"{label}: {status.state}: {status.detail}")
        detail = "both signers are trusted for the time of issue"
    else:
        pinned = set(trusted_key_ids or ())
        issues = [
            f"{label}: signer {m.key_id} is not a trusted key"
            for label, m, _ in manifests
            if m.key_id not in pinned
        ]
        detail = "both signers are pinned; expiry and revocation were not evaluated"
    return Check("signer_trust", not issues, "; ".join(issues) or detail)


def _chronology(
    expected: ExpectedManifest,
    completion: CompletionManifest,
    proof: TimeProof | None,
    require_time_proof: bool,
    skew: timedelta,
) -> tuple[Check, CommitmentTime]:
    steps = (
        ("expected.created_at", expected.created_at),
        ("expected.issued_at", expected.issued_at),
        ("completion.started_at", completion.started_at),
        ("completion.completed_at", completion.completed_at),
        ("completion.issued_at", completion.issued_at),
    )
    issues: list[str] = []
    at: dict[str, datetime] = {}
    for name, value in steps:
        try:
            # Whole seconds: issued_at carries no more, so 10:00:00.4 is not
            # earlier or later than an issue at 10:00:00.
            at[name] = parse_time(value or "").replace(microsecond=0)
        except ValueError as exc:
            issues.append(f"{name}: {exc}")
    known = [name for name, _ in steps if name in at]
    for a, b in pairwise(known):
        if at[a] > at[b] + skew:
            issues.append(f"{a} ({at[a].isoformat()}) is after {b} ({at[b].isoformat()})")

    basis: Literal["declared", "verified", "rejected"] = "declared"
    if proof is None:
        if require_time_proof:
            issues.append("a time proof of the commitment is required and none was supplied")
    else:
        problem = None
        issued, started = at.get("expected.issued_at"), at.get("completion.started_at")
        proven = proof.proven_at.replace(microsecond=0)
        if not is_verified(proof):
            problem = "it was not verified by a TimestampVerifier"
        elif proof.covers_hash != expected.content_hash:
            problem = "it covers another document"
        elif issued is None or started is None:
            problem = "the declared dates cannot be read"
        elif proven > started + skew:
            problem = f"it proves the commitment at {proven.isoformat()}, after the declared start"
        elif proven < issued - skew:
            problem = f"it predates the declared issue ({proven.isoformat()})"
        basis = "rejected" if problem else "verified"
        if problem:
            issues.append(f"the time proof does not count: {problem}")

    detail = (
        "the declared dates are in order, and a verified proof places the commitment "
        "before the declared start"
        if basis == "verified"
        else "the declared dates are in order; they are the signer's word, not a proof of time"
    )
    if skew:
        detail += f" (clock difference allowed: {skew.total_seconds():g} s)"
    return (
        Check("chronology", not issues, "; ".join(issues) or detail),
        CommitmentTime(
            basis,
            expected.issued_at,
            proof.proven_at.isoformat() if proof else None,
            proof.source if proof else None,
        ),
    )


def reconcile(
    expected: ExpectedManifest,
    completion: CompletionManifest,
    *,
    verdict_text_hashes: dict[str, str] | None = None,
    recomputed_merkle_root: str | None = None,
    abstained_ids: Iterable[str] | None = None,
    trusted_key_ids: Iterable[str] | None = None,
    trusted_keys: Iterable[TrustedKey] | None = None,
    expected_time_proof: TimeProof | None = None,
    completion_time_proof: TimeProof | None = None,
    require_time_proof: bool = False,
    max_clock_skew: timedelta = timedelta(0),
) -> ReconciliationReport:
    """Run the checks of `CHECKS`. Each is reported separately; none implies another.

    `verdict_text_hashes` maps item_id -> sha256 of the item text as the run
    actually assessed it. `recomputed_merkle_root` is the root recomputed from
    the leaves presented. `abstained_ids` are the items whose verdict is an
    abstention.

    Trust: pass `trusted_keys` (see `load_trusted_keys`), which applies
    validity windows and revocation, or `trusted_key_ids`, which only pins
    identities. With neither, `signer_trust` is not checked.

    Time: a proof counts only if a `TimestampVerifier` returned it and it
    covers this manifest's `content_hash`. `require_time_proof` refuses a
    commitment whose date is merely declared. `max_clock_skew` allows for the
    clocks of two machines; it is zero unless the caller says otherwise.
    """
    if trusted_key_ids is not None and trusted_keys is not None:
        raise ValueError("pass trusted_keys or trusted_key_ids, not both")
    if max_clock_skew < timedelta(0):
        raise ValueError("max_clock_skew cannot be negative")

    checks: list[Check] = []
    exp_ids, got_ids = expected.expected_ids, completion.verdict_ids
    exp_set, got_set = set(exp_ids), set(got_ids)

    # Signatures: integrity under the embedded key.
    sig_issues = [
        f"{label}: {issue}"
        for label, m in (("expected", expected), ("completion", completion))
        for issue in verify_manifest(m)[1]
    ]
    checks.append(
        Check(
            "signatures",
            not sig_issues,
            "; ".join(sig_issues) or "both are unmodified under the key each one names",
        )
    )

    # Trust: whose key it is.
    checks.append(
        _signer_trust(
            (
                ("expected", expected, expected_time_proof),
                ("completion", completion, completion_time_proof),
            ),
            trusted_key_ids,
            trusted_keys,
        )
    )

    bind_issues = check_binding(expected, completion)
    try:
        if completion.expected_manifest_sha256 != manifest_sha256(expected):
            bind_issues.insert(
                0, "expected_manifest_sha256 does not match the expected manifest supplied"
            )
    except ValueError as exc:
        bind_issues.insert(0, str(exc))
    checks.append(Check("manifest_binding", not bind_issues, "; ".join(bind_issues)))

    chronology, commitment_time = _chronology(
        expected, completion, expected_time_proof, require_time_proof, max_clock_skew
    )
    checks.append(chronology)

    n_ok = len(got_ids) == len(exp_ids) == expected.expected_count == completion.verdict_count
    checks.append(
        Check(
            "cardinality",
            n_ok,
            f"expected {expected.expected_count} ({len(exp_ids)} listed), "
            f"declared {completion.verdict_count}, present {len(got_ids)}",
        )
    )

    counter_issues = check_counters(expected, completion, abstained_ids=abstained_ids)
    if counter_issues or abstained_ids is not None:
        checks.append(
            Check(
                "counters",
                not counter_issues,
                "; ".join(counter_issues)
                or f"{completion.committed_count} committed, {completion.abstention_count} "
                "abstention(s), as recounted from the verdicts",
            )
        )
    else:
        checks.append(
            Check(
                "counters",
                False,
                "not checked: abstained_ids was not supplied, so abstention_count is only declared",
                checked=False,
            )
        )

    missing = sorted(exp_set - got_set)
    checks.append(
        Check(
            "no_omissions", not missing, f"{len(missing)} expected item(s) never assessed", missing
        )
    )

    surplus = sorted(got_set - exp_set)
    checks.append(
        Check(
            "no_surplus",
            not surplus,
            f"{len(surplus)} verdict(s) for items never committed to",
            surplus,
        )
    )

    dupes = sorted(i for i, n in Counter(got_ids).items() if n > 1)
    checks.append(
        Check("no_duplicates", not dupes, f"{len(dupes)} item(s) assessed more than once", dupes)
    )

    if verdict_text_hashes is None:
        checks.append(
            Check(
                "identifier_integrity",
                False,
                "not checked: no per-item text hashes supplied",
                checked=False,
            )
        )
    else:
        pairs = [(i, verdict_text_hashes.get(i, "")) for i in exp_ids]
        recomputed = expected_digest(pairs)
        bad = [i for i in exp_ids if i not in verdict_text_hashes]
        ok = recomputed == expected.expected_digest and not bad
        checks.append(
            Check(
                "identifier_integrity",
                ok,
                "expected_digest recomputes"
                if ok
                else "item text does not match what the expected manifest bound to these ids",
                bad,
            )
        )

    common = [i for i in got_ids if i in exp_set]
    order_ok = common == [i for i in exp_ids if i in got_set]
    checks.append(
        Check(
            "ordering",
            order_ok,
            "verdict order follows the committed order"
            if order_ok
            else "verdicts are not in the committed order",
        )
    )

    if completion.merkle_scheme != MERKLE_SCHEME:
        checks.append(
            Check("set_integrity", False, f"unknown merkle_scheme {completion.merkle_scheme!r}")
        )
    elif recomputed_merkle_root is None:
        checks.append(
            Check("set_integrity", False, "not checked: no recomputed root supplied", checked=False)
        )
    else:
        ok = recomputed_merkle_root == completion.merkle_root
        checks.append(
            Check(
                "set_integrity",
                ok,
                f"declared {completion.merkle_root[:16]}..., "
                f"recomputed {recomputed_merkle_root[:16]}...",
            )
        )

    return ReconciliationReport(checks, Execution(completion.status), commitment_time)


__all__ = [
    "BINDING_FIELDS",
    "CHECKS",
    "COMPLETION_SCHEMA",
    "EXECUTION_STATUSES",
    "EXPECTED_SCHEMA",
    "MERKLE_SCHEME",
    "Check",
    "CommitmentTime",
    "CompletionManifest",
    "Execution",
    "ExpectedManifest",
    "ReconciliationReport",
    "build_expected",
    "check_binding",
    "check_counters",
    "expected_digest",
    "manifest_sha256",
    "reconcile",
    "sha256_hex",
    "sign_manifest",
    "verify_manifest",
]
