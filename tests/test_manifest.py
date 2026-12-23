"""Tests for the dual-manifest run accounting, including negative cases.

The negative tests are the point: each one constructs a run that would pass a
naive "the Merkle root verifies, therefore the run is complete" check, and
asserts that reconciliation catches it and names the offending ids.
"""

from __future__ import annotations

import pytest

from vidimus.audit.keys import generate_keypair
from vidimus.audit.manifest import (
    BINDING_FIELDS,
    CompletionManifest,
    ExpectedManifest,
    build_expected,
    check_binding,
    expected_digest,
    manifest_sha256,
    reconcile,
    sha256_hex,
    sign_manifest,
    verify_manifest,
)

ITEMS = [(f"R{i:02d}", sha256_hex(f"requirement text {i}")) for i in range(1, 6)]
TEXT_HASHES = dict(ITEMS)


@pytest.fixture
def kp():
    return generate_keypair()


def make_expected() -> ExpectedManifest:
    return build_expected(
        run_id="run-1",
        org_id_sha256=sha256_hex("org-acme"),
        source_document_sha256=sha256_hex("impl-doc"),
        extractor_version="1.4.0",
        extractor_config_sha256=sha256_hex("cfg"),
        spec_id="ts38331",
        spec_version="19.3.0",
        spec_release="Rel-19",
        items=ITEMS,
    )


def make_completion(exp: ExpectedManifest, ids=None, root="r" * 64) -> CompletionManifest:
    ids = list(exp.expected_ids) if ids is None else list(ids)
    return CompletionManifest(
        expected_manifest_sha256=manifest_sha256(exp),
        run_id=exp.run_id,
        org_id_sha256=exp.org_id_sha256,
        source_document_sha256=exp.source_document_sha256,
        spec_id=exp.spec_id,
        spec_version=exp.spec_version,
        spec_release=exp.spec_release,
        verdict_ids=ids,
        verdict_count=len(ids),
        committed_count=len(ids),
        abstention_count=0,
        merkle_root=root,
        calibration_version="cal-102be0bdb9d1",
        model_ids={"assessor": "m-a", "verifier": "m-v"},
        guard_config={"gap_guard": "verifier"},
        started_at="2026-12-21T10:00:00Z",
        completed_at="2026-12-21T10:30:00Z",
        status="complete",
    )


def full(exp, comp, **kw):
    return reconcile(
        exp,
        comp,
        verdict_text_hashes=kw.get("hashes", TEXT_HASHES),
        recomputed_merkle_root=kw.get("root", comp.merkle_root),
        trusted_key_ids=kw.get("trusted"),
    )


def failed_names(report) -> set[str]:
    return {c.name for c in report.failed}


# --------------------------------------------------------------------------
# Positive path
# --------------------------------------------------------------------------
def test_expected_manifest_signs_and_verifies(kp):
    exp = sign_manifest(make_expected(), kp)
    ok, issues = verify_manifest(exp)
    assert ok, issues
    assert exp.expected_count == 5
    assert exp.key_id == kp.fingerprint


def test_clean_run_reconciles(kp):
    exp = sign_manifest(make_expected(), kp)
    comp = sign_manifest(make_completion(exp), kp)
    rep = full(exp, comp, trusted=[kp.fingerprint])
    assert rep.complete, [c.__dict__ for c in rep.failed]
    # Nine checks: signatures/trust and manifest binding are reported
    # separately, because a genuinely signed manifest can still describe
    # another run.
    assert len(rep.checks) == 9
    assert [c.name for c in rep.checks] == [
        "signatures_and_trust",
        "manifest_binding",
        "cardinality",
        "no_omissions",
        "no_surplus",
        "no_duplicates",
        "identifier_integrity",
        "ordering",
        "set_integrity",
    ]


def test_report_states_what_it_does_not_establish(kp):
    exp = sign_manifest(make_expected(), kp)
    comp = sign_manifest(make_completion(exp), kp)
    d = full(exp, comp).as_dict()
    assert "factually correct" in d["note"]


# --------------------------------------------------------------------------
# Negative: the cases a root-only check would miss
# --------------------------------------------------------------------------
def test_omission_is_caught_and_named(kp):
    """A worker dies; four of five verdicts exist. The root over those four
    verifies perfectly."""
    exp = sign_manifest(make_expected(), kp)
    comp = sign_manifest(make_completion(exp, ids=[i for i, _ in ITEMS][:4]), kp)
    rep = full(exp, comp)
    assert not rep.complete
    assert "no_omissions" in failed_names(rep)
    missing = next(c for c in rep.checks if c.name == "no_omissions")
    assert missing.ids == ["R05"]


def test_surplus_verdict_is_caught(kp):
    exp = sign_manifest(make_expected(), kp)
    comp = sign_manifest(make_completion(exp, ids=[i for i, _ in ITEMS] + ["R99"]), kp)
    rep = full(exp, comp)
    assert "no_surplus" in failed_names(rep)
    assert next(c for c in rep.checks if c.name == "no_surplus").ids == ["R99"]


def test_duplicate_masking_an_omission_is_caught(kp):
    """R01 twice, R05 never: cardinality alone would pass."""
    ids = ["R01", "R01", "R02", "R03", "R04"]
    exp = sign_manifest(make_expected(), kp)
    comp = sign_manifest(make_completion(exp, ids=ids), kp)
    rep = full(exp, comp)
    names = failed_names(rep)
    assert "no_duplicates" in names and "no_omissions" in names
    # cardinality passes, which is exactly why the other two checks exist
    assert next(c for c in rep.checks if c.name == "cardinality").passed


def test_text_substituted_under_a_kept_id_is_caught(kp):
    """Ids all present and in order, but one item's text changed."""
    exp = sign_manifest(make_expected(), kp)
    comp = sign_manifest(make_completion(exp), kp)
    tampered = dict(TEXT_HASHES)
    tampered["R03"] = sha256_hex("a different requirement entirely")
    rep = full(exp, comp, hashes=tampered)
    assert "identifier_integrity" in failed_names(rep)
    assert next(c for c in rep.checks if c.name == "no_omissions").passed


def test_reordering_is_reported(kp):
    exp = sign_manifest(make_expected(), kp)
    ids = list(exp.expected_ids)
    ids[0], ids[-1] = ids[-1], ids[0]
    comp = sign_manifest(make_completion(exp, ids=ids), kp)
    rep = full(exp, comp)
    assert "ordering" in failed_names(rep)
    # the set is intact, so these still pass
    assert next(c for c in rep.checks if c.name == "no_omissions").passed
    assert next(c for c in rep.checks if c.name == "cardinality").passed


def test_merkle_root_mismatch_is_caught(kp):
    exp = sign_manifest(make_expected(), kp)
    comp = sign_manifest(make_completion(exp), kp)
    rep = full(exp, comp, root="f" * 64)
    assert "set_integrity" in failed_names(rep)


def test_unchecked_inputs_fail_closed(kp):
    """Omitting the text hashes or the recomputed root must not pass silently."""
    exp = sign_manifest(make_expected(), kp)
    comp = sign_manifest(make_completion(exp), kp)
    rep = reconcile(exp, comp)
    names = failed_names(rep)
    assert "identifier_integrity" in names and "set_integrity" in names
    assert "not checked" in next(c for c in rep.checks if c.name == "set_integrity").detail


# --------------------------------------------------------------------------
# Negative: binding
# --------------------------------------------------------------------------
@pytest.mark.parametrize("field_name", BINDING_FIELDS)
def test_binding_field_mismatch_is_caught(kp, field_name):
    """A completion manifest that verifies on its own but describes another
    run, tenant, document or specification."""
    exp = sign_manifest(make_expected(), kp)
    comp = make_completion(exp)
    setattr(comp, field_name, "something-else")
    comp = sign_manifest(comp, kp)
    assert check_binding(exp, comp)
    rep = full(exp, comp)
    assert "manifest_binding" in failed_names(rep)


def test_wrong_expected_manifest_hash_is_caught(kp):
    exp = sign_manifest(make_expected(), kp)
    comp = make_completion(exp)
    comp.expected_manifest_sha256 = "0" * 64
    comp = sign_manifest(comp, kp)
    rep = full(exp, comp)
    detail = next(c for c in rep.checks if c.name == "manifest_binding").detail
    assert "expected_manifest_sha256" in detail


def test_swapped_expected_manifest_is_caught(kp):
    """Two real runs; the completion of one presented against the expectation
    of the other. Both manifests are genuinely signed."""
    exp_a = sign_manifest(make_expected(), kp)
    other = make_expected()
    other.run_id = "run-2"
    exp_b = sign_manifest(other, kp)
    comp_b = sign_manifest(make_completion(exp_b), kp)
    rep = full(exp_a, comp_b)
    assert "manifest_binding" in failed_names(rep)


# --------------------------------------------------------------------------
# Negative: signatures
# --------------------------------------------------------------------------
def test_tampered_body_breaks_the_signature(kp):
    exp = sign_manifest(make_expected(), kp)
    exp.expected_count = 4  # edited after signing
    ok, issues = verify_manifest(exp)
    assert not ok and any("content_hash" in i for i in issues)


def test_unsigned_manifest_does_not_verify():
    ok, issues = verify_manifest(make_expected())
    assert not ok and issues == ["manifest is not signed"]


def test_signature_from_another_key_is_caught(kp):
    exp = sign_manifest(make_expected(), kp)
    other = generate_keypair()
    exp.public_key = other.public_key_hex  # claim a different signer
    ok, _issues = verify_manifest(exp)
    assert not ok


def test_untrusted_signer_fails_trust_but_not_integrity(kp):
    """Integrity and provenance are separate claims and reported separately."""
    exp = sign_manifest(make_expected(), kp)
    comp = sign_manifest(make_completion(exp), kp)
    assert verify_manifest(exp)[0] and verify_manifest(comp)[0]
    rep = full(exp, comp, trusted=["0" * 64])
    sig = next(c for c in rep.checks if c.name == "signatures_and_trust")
    assert not sig.passed and "not a trusted key" in sig.detail


# --------------------------------------------------------------------------
# Construction guards
# --------------------------------------------------------------------------
def test_duplicate_expected_ids_are_refused_at_construction():
    with pytest.raises(ValueError, match="duplicates"):
        build_expected(
            run_id="r",
            org_id_sha256="o",
            source_document_sha256="d",
            extractor_version="1",
            extractor_config_sha256="c",
            spec_id="s",
            spec_version="v",
            spec_release="rel",
            items=[("R01", "h1"), ("R01", "h2")],
        )


def test_unsigned_manifest_cannot_be_referenced_by_hash():
    with pytest.raises(ValueError, match="signed"):
        manifest_sha256(make_expected())


def test_expected_digest_is_order_sensitive():
    a = expected_digest(ITEMS)
    b = expected_digest(list(reversed(ITEMS)))
    assert a != b


def test_expected_digest_binds_text_not_only_id():
    swapped = [(ITEMS[0][0], sha256_hex("other")), *ITEMS[1:]]
    assert expected_digest(swapped) != expected_digest(ITEMS)


def test_signing_is_deterministic_for_a_fixed_timestamp(kp):
    a = sign_manifest(make_expected(), kp, issued_at="2026-12-21T00:00:00Z")
    b = sign_manifest(make_expected(), kp, issued_at="2026-12-21T00:00:00Z")
    assert a.content_hash == b.content_hash
