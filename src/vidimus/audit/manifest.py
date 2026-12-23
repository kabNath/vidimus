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

`reconcile()` then runs eight independent checks and reports each separately.
A run is complete only when all eight hold.

What this cannot establish
--------------------------
That the extractor found every item in the source document. That is a recall
question about extraction, answerable only by evaluation against a
human-labelled set. Cryptography bounds the accounting, not the judgement.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Final, Literal

from pydantic import BaseModel, Field

from vidimus.audit.canonical import canonicalize
from vidimus.audit.keys import KeyPair, public_key_from_hex
from vidimus.audit.signing import sign_hex, verify_hex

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
    verdict_count: int = Field(ge=0)
    committed_count: int = Field(ge=0)
    abstention_count: int = Field(ge=0)
    merkle_root: str
    merkle_scheme: str = "rfc6962-v1"
    calibration_version: str
    model_ids: dict[str, str] = Field(default_factory=dict)
    guard_config: dict[str, str] = Field(default_factory=dict)
    started_at: str
    completed_at: str
    status: str  # "complete" | "failed" | "partial"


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
    """Integrity only: the hash recomputes and the signature verifies."""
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
    except Exception as exc:  # malformed key material
        issues.append(f"public key unusable: {type(exc).__name__}")
    if m.public_key and sha256_hex(bytes.fromhex(m.public_key)) != m.key_id:
        issues.append("key_id is not the fingerprint of public_key")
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


# --------------------------------------------------------------------------
# Reconciliation
# --------------------------------------------------------------------------
@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""
    ids: list[str] = field(default_factory=list)


@dataclass
class ReconciliationReport:
    checks: list[Check]

    @property
    def complete(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def as_dict(self) -> dict[str, Any]:
        return {
            "complete": self.complete,
            "checks": [
                {"name": c.name, "passed": c.passed, "detail": c.detail, "ids": c.ids}
                for c in self.checks
            ],
            "note": (
                "Completeness here means the run accounted for every item the "
                "extractor committed to before assessment. It is not evidence "
                "that any verdict is factually correct, nor that the extractor "
                "found every item in the source document."
            ),
        }


def reconcile(
    expected: ExpectedManifest,
    completion: CompletionManifest,
    *,
    verdict_text_hashes: dict[str, str] | None = None,
    recomputed_merkle_root: str | None = None,
    trusted_key_ids: Iterable[str] | None = None,
) -> ReconciliationReport:
    """The eight checks. Each is reported separately; none implies another.

    `verdict_text_hashes` maps item_id -> sha256 of the item text as the run
    actually assessed it, for the identifier-integrity check.
    `recomputed_merkle_root` is the root recomputed from the leaves presented.
    """
    checks: list[Check] = []
    exp_ids, got_ids = expected.expected_ids, completion.verdict_ids
    exp_set, got_set = set(exp_ids), set(got_ids)

    # 1. signatures, trust and binding
    sig_issues: list[str] = []
    for label, m in (("expected", expected), ("completion", completion)):
        ok, issues = verify_manifest(m)
        sig_issues += [f"{label}: {i}" for i in issues]
    if trusted_key_ids is not None:
        trusted = set(trusted_key_ids)
        for label, m in (("expected", expected), ("completion", completion)):
            if m.key_id not in trusted:
                sig_issues.append(f"{label}: signer {m.key_id} is not a trusted key")
    checks.append(Check("signatures_and_trust", not sig_issues, "; ".join(sig_issues)))

    bind_issues = check_binding(expected, completion)
    try:
        if completion.expected_manifest_sha256 != manifest_sha256(expected):
            bind_issues.insert(
                0, "expected_manifest_sha256 does not match the expected manifest supplied"
            )
    except ValueError as exc:
        bind_issues.insert(0, str(exc))
    checks.append(Check("manifest_binding", not bind_issues, "; ".join(bind_issues)))

    # 2. cardinality
    n_ok = len(got_ids) == expected.expected_count == completion.verdict_count
    checks.append(
        Check(
            "cardinality",
            n_ok,
            f"expected {expected.expected_count}, declared {completion.verdict_count}, "
            f"present {len(got_ids)}",
        )
    )

    # 3. omission
    missing = sorted(exp_set - got_set)
    checks.append(
        Check(
            "no_omissions", not missing, f"{len(missing)} expected item(s) never assessed", missing
        )
    )

    # 4. surplus
    surplus = sorted(got_set - exp_set)
    checks.append(
        Check(
            "no_surplus",
            not surplus,
            f"{len(surplus)} verdict(s) for items never committed to",
            surplus,
        )
    )

    # 5. duplicates
    dupes = sorted({i for i in got_ids if got_ids.count(i) > 1})
    checks.append(
        Check("no_duplicates", not dupes, f"{len(dupes)} item(s) assessed more than once", dupes)
    )

    # 6. identifier integrity
    if verdict_text_hashes is None:
        checks.append(
            Check("identifier_integrity", False, "not checked: no per-item text hashes supplied")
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

    # 7. ordering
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

    # 8. set integrity
    if recomputed_merkle_root is None:
        checks.append(Check("set_integrity", False, "not checked: no recomputed root supplied"))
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

    return ReconciliationReport(checks)


__all__ = [
    "BINDING_FIELDS",
    "COMPLETION_SCHEMA",
    "EXPECTED_SCHEMA",
    "Check",
    "CompletionManifest",
    "ExpectedManifest",
    "ReconciliationReport",
    "build_expected",
    "check_binding",
    "expected_digest",
    "manifest_sha256",
    "reconcile",
    "sha256_hex",
    "sign_manifest",
    "verify_manifest",
]
