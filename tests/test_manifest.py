"""Tests for the dual-manifest run accounting, including negative cases.

The negative tests are the point: each one constructs a run that would pass a
naive "the Merkle root verifies, therefore the run is complete" check, and
asserts that reconciliation catches it and names the offending ids.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from vidimus.audit.keys import generate_keypair
from vidimus.audit.manifest import (
    BINDING_FIELDS,
    CHECKS,
    CompletionManifest,
    ExpectedManifest,
    build_expected,
    check_binding,
    check_counters,
    expected_digest,
    manifest_sha256,
    reconcile,
    sha256_hex,
    verify_manifest,
)
from vidimus.audit.manifest import sign_manifest as _sign
from vidimus.audit.trust import TimeProof, TimestampVerifier, load_trusted_keys

ITEMS = [(f"R{i:02d}", sha256_hex(f"requirement text {i}")) for i in range(1, 6)]
TEXT_HASHES = dict(ITEMS)


CREATED, COMMITTED = "2026-12-21T09:58:00Z", "2026-12-21T09:59:00Z"
STARTED, COMPLETED = "2026-12-21T10:00:00Z", "2026-12-21T10:30:00Z"
SIGNED = "2026-12-21T10:30:00Z"


def sign_manifest(m, keypair, *, issued_at=None):
    """Signed at the time this kind of manifest would be, unless told otherwise."""
    default = COMMITTED if isinstance(m, ExpectedManifest) else SIGNED
    return _sign(m, keypair, issued_at=issued_at or default)


@pytest.fixture
def kp():
    return generate_keypair()


def make_expected() -> ExpectedManifest:
    m = build_expected(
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
    m.created_at = CREATED
    return m


def make_completion(exp: ExpectedManifest, ids=None, root="r" * 64, **over) -> CompletionManifest:
    ids = list(exp.expected_ids) if ids is None else list(ids)
    fields = {
        "expected_manifest_sha256": manifest_sha256(exp),
        "run_id": exp.run_id,
        "org_id_sha256": exp.org_id_sha256,
        "source_document_sha256": exp.source_document_sha256,
        "spec_id": exp.spec_id,
        "spec_version": exp.spec_version,
        "spec_release": exp.spec_release,
        "verdict_ids": ids,
        "verdict_count": len(ids),
        "committed_count": exp.expected_count,
        "abstention_count": 0,
        "merkle_root": root,
        "calibration_version": "cal-102be0bdb9d1",
        "model_ids": {"assessor": "m-a", "verifier": "m-v"},
        "guard_config": {"gap_guard": "verifier"},
        "started_at": STARTED,
        "completed_at": COMPLETED,
        "status": "complete",
    }
    return CompletionManifest(**{**fields, **over})


def full(exp, comp, *, hashes=TEXT_HASHES, root=None, trusted=None, abstained=(), **kw):
    if trusted is None and "trusted_keys" not in kw:
        trusted = [exp.key_id]
    return reconcile(
        exp,
        comp,
        verdict_text_hashes=hashes,
        recomputed_merkle_root=root or comp.merkle_root,
        abstained_ids=abstained,
        trusted_key_ids=trusted,
        **kw,
    )


def by_name(report, name):
    return next(c for c in report.checks if c.name == name)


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
    assert tuple(c.name for c in rep.checks) == CHECKS
    assert list(CHECKS) == [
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
    unchecked = {c.name for c in rep.checks if c.outcome == "not_checked"}
    assert unchecked == {"signer_trust", "counters", "identifier_integrity", "set_integrity"}
    assert unchecked == failed_names(rep)
    assert not rep.evidence_complete and not rep.complete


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
    assert by_name(rep, "signatures").passed
    trust = by_name(rep, "signer_trust")
    assert trust.outcome == "failed" and "not a trusted key" in trust.detail
    assert not rep.complete


def test_valid_signatures_without_a_trust_list_do_not_pass_as_trust(kp):
    """REGRESSION. With no trust list, anybody's well-signed run was reported
    complete under a check named signatures_and_trust."""
    rep = reconcile(
        *signed_run(kp),
        verdict_text_hashes=TEXT_HASHES,
        recomputed_merkle_root="r" * 64,
        abstained_ids=[],
    )
    assert by_name(rep, "signatures").passed
    assert by_name(rep, "signer_trust").outcome == "not_checked"
    assert not rep.complete
    # An empty list is a decision: nobody is trusted.
    assert by_name(full(*signed_run(kp), trusted=[]), "signer_trust").outcome == "failed"


def test_malformed_key_material_is_reported_not_raised(kp):
    """REGRESSION: a public key that is not hexadecimal raised ValueError."""
    exp = sign_manifest(make_expected(), kp)
    exp.public_key = "zz"
    ok, issues = verify_manifest(exp)
    assert not ok and any("public key unusable" in i for i in issues)
    exp.public_key = None
    assert not verify_manifest(exp)[0]


def test_a_field_the_signature_does_not_cover_is_refused(kp):
    """REGRESSION: it was dropped on loading, and the rest verified."""
    raw = sign_manifest(make_expected(), kp).model_dump()
    assert ExpectedManifest(**raw)
    with pytest.raises(ValueError, match="approved_by"):
        ExpectedManifest(**raw, approved_by="somebody")


# --------------------------------------------------------------------------
# Trust: validity windows and revocation, not only identity
# --------------------------------------------------------------------------
def signed_run(kp, *, comp_key=None, **over):
    exp = sign_manifest(make_expected(), kp)
    return exp, sign_manifest(make_completion(exp, **over), comp_key or kp)


def trusted(kp, **window):
    return load_trusted_keys(
        [{"key_id": kp.fingerprint, "public_key": kp.public_key_hex, **window}]
    )


def test_a_current_key_is_trusted(kp):
    rep = full(*signed_run(kp), trusted_keys=trusted(kp, valid_from="2026-01-01T00:00:00Z"))
    assert rep.complete, rep.failed


@pytest.mark.parametrize(
    ("window", "state"),
    [
        ({"valid_from": "2027-01-01T00:00:00Z"}, "not_yet_valid"),
        ({"valid_until": "2026-12-01T00:00:00Z"}, "expired"),
        # The run declares an earlier date. A declaration does not beat the end of a key.
        ({"valid_until": "2027-01-01T00:00:00Z"}, "expired"),
        ({"revoked_at": "2026-12-01T00:00:00Z", "revocation_reason": "stolen"}, "revoked"),
        ({"revoked_at": "2027-01-01T00:00:00Z", "revocation_reason": "stolen"}, "revoked"),
    ],
)
def test_the_end_of_a_key_ends_its_trust_not_its_signature(kp, window, state):
    rep = full(*signed_run(kp), trusted_keys=trusted(kp, **window))
    assert by_name(rep, "signatures").passed
    trust = by_name(rep, "signer_trust")
    assert not trust.passed and state in trust.detail
    assert not rep.complete


def test_time_proofs_restore_trust_in_both_signatures_or_neither(kp):
    exp, comp = signed_run(kp)
    keys = trusted(kp, revoked_at="2027-01-01T00:00:00Z", revocation_reason="stolen")
    proofs = {
        "expected_time_proof": proof_for(exp, "2026-12-21T09:59:30Z"),
        "completion_time_proof": proof_for(comp, "2026-12-21T10:31:00Z"),
    }
    assert full(exp, comp, trusted_keys=keys, **proofs).complete
    for one in proofs:
        rest = {k: v for k, v in proofs.items() if k != one}
        assert not by_name(full(exp, comp, trusted_keys=keys, **rest), "signer_trust").passed


def test_one_unknown_signer_out_of_two_is_enough_to_fail(kp):
    rep = full(*signed_run(kp, comp_key=generate_keypair()), trusted_keys=trusted(kp))
    assert "completion" in by_name(rep, "signer_trust").detail
    assert "expected" not in by_name(rep, "signer_trust").detail


def test_the_two_ways_to_say_who_is_trusted_exclude_each_other(kp):
    with pytest.raises(ValueError, match="not both"):
        full(*signed_run(kp), trusted=[kp.fingerprint], trusted_keys=trusted(kp))


# --------------------------------------------------------------------------
# Chronology: declared dates, and proofs of time
# --------------------------------------------------------------------------
class CheckingVerifier(TimestampVerifier):
    """A test double: it accepts what it is given. No real one ships."""

    def verify(self, proof, content_hash):
        return self._accept(proof)


def claim_for(m, at, covers=None):
    return TimeProof(
        source="rfc3161",
        proven_at=datetime.fromisoformat(at.replace("Z", "+00:00")),
        covers_hash=covers or m.content_hash,
    )


def proof_for(m, at, covers=None):
    return CheckingVerifier().verify(claim_for(m, at, covers), m.content_hash)


def dated(kp, issued=COMMITTED, signed=SIGNED, created=CREATED, **over):
    exp = make_expected()
    exp.created_at = created
    exp = sign_manifest(exp, kp, issued_at=issued)
    return exp, sign_manifest(make_completion(exp, **over), kp, issued_at=signed)


@pytest.mark.parametrize(
    "dates",
    [
        {"issued": "2026-12-31T00:00:00Z"},  # REGRESSION: committed after everything
        {"issued": "2026-12-21T10:00:01Z"},  # one second after the start
        {"created": "2026-12-21T09:59:01Z"},
        {"started_at": "2026-12-21T10:31:00Z"},
        {"completed_at": "2026-12-21T10:30:01Z"},  # signed before it ended
        {"started_at": "2026-12-21T10:00:00"},  # no timezone
        {"completed_at": "yesterday"},
        {"started_at": ""},
    ],
)
def test_dates_out_of_order_or_unreadable_are_caught(kp, dates):
    rep = full(*dated(kp, **dates))
    assert failed_names(rep) == {"chronology"}
    assert not rep.complete


def test_offsets_and_fractions_are_compared_as_instants(kp):
    ok = dated(
        kp,
        issued="2026-12-21T18:00:00+08:00",
        started_at="2026-12-21T10:00:00.001Z",
        completed_at="2026-12-21T10:30:00.999Z",  # issued_at only carries whole seconds
    )
    assert full(*ok).complete


def test_a_declared_order_is_reported_as_declared(kp):
    rep = full(*dated(kp))
    assert rep.complete
    assert rep.commitment_time.basis == "declared"
    assert "not a proof of time" in by_name(rep, "chronology").detail
    assert "declared, not on a proof of time" in rep.as_dict()["note"]


def test_a_required_proof_that_is_missing_fails(kp):
    rep = full(*dated(kp), require_time_proof=True)
    assert failed_names(rep) == {"chronology"}
    assert rep.commitment_time.basis == "declared"


def test_a_verified_proof_is_reported_as_such_with_its_limit(kp):
    exp, comp = dated(kp)
    proof = proof_for(exp, "2026-12-21T09:59:30Z")
    rep = full(exp, comp, expected_time_proof=proof, require_time_proof=True)
    assert rep.complete
    d = rep.as_dict()
    assert d["commitment_time"]["basis"] == "verified"
    assert d["commitment_time"]["source"] == "rfc3161"
    assert "when assessment began is declared by the signer" in d["note"]


def test_proofs_that_do_not_count_fail_even_when_none_was_required(kp):
    exp, comp = dated(kp)
    flipped = claim_for(exp, "2026-12-21T09:59:30Z")
    object.__setattr__(flipped, "verified", True)
    for proof, why in (
        (claim_for(exp, "2026-12-21T09:59:30Z"), "not verified"),
        (flipped, "not verified"),
        (proof_for(exp, "2026-12-21T09:59:30Z", covers=comp.content_hash), "another document"),
        (proof_for(exp, "2026-12-21T10:15:00Z"), "after the declared start"),
        (proof_for(exp, "2026-12-20T00:00:00Z"), "predates the declared issue"),
    ):
        rep = full(exp, comp, expected_time_proof=proof)
        assert failed_names(rep) == {"chronology"}, why
        assert why in by_name(rep, "chronology").detail
        assert rep.commitment_time.basis == "rejected"


def test_a_clock_difference_is_allowed_only_when_asked_for_and_is_reported(kp):
    late = dated(kp, issued="2026-12-21T10:00:03Z")
    assert not full(*late).complete
    rep = full(*late, max_clock_skew=timedelta(seconds=3))
    assert rep.complete and "3 s" in by_name(rep, "chronology").detail
    assert not full(*late, max_clock_skew=timedelta(seconds=2)).complete
    with pytest.raises(ValueError, match="negative"):
        full(*late, max_clock_skew=timedelta(seconds=-1))


def test_signing_now_gives_dates_reconcile_accepts(kp):
    """The default issued_at, not the fixed dates of this file."""
    exp = _sign(build_expected(**dict.fromkeys(BUILD, "x"), items=ITEMS), kp)
    now = datetime.now(timezone.utc).isoformat()
    comp = make_completion(exp, started_at=now, completed_at=now)
    assert full(exp, _sign(comp, kp)).complete


BUILD = (
    "run_id",
    "org_id_sha256",
    "source_document_sha256",
    "extractor_version",
    "extractor_config_sha256",
    "spec_id",
    "spec_version",
    "spec_release",
)


# --------------------------------------------------------------------------
# Complete evidence is not a successful run
# --------------------------------------------------------------------------
@pytest.mark.parametrize("status", ["failed", "partial", "Complete", ""])
def test_complete_evidence_of_a_run_that_did_not_succeed(kp, status):
    """REGRESSION: a run declared `failed` was reported complete."""
    rep = full(*signed_run(kp, status=status))
    assert rep.evidence_complete and not rep.failed
    assert not rep.execution.succeeded and not rep.complete
    d = rep.as_dict()
    assert (d["complete"], d["evidence_complete"]) == (False, True)
    assert d["execution"]["status"] == status
    assert "declared by the signer" in d["execution"]["detail"]


def test_a_declared_success_does_not_hide_missing_evidence(kp):
    rep = full(*signed_run(kp, ids=["R01", "R02"]))
    assert rep.execution.succeeded
    assert not rep.evidence_complete and not rep.complete


# --------------------------------------------------------------------------
# Counters
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("counters", "abstained"),
    [
        ({"committed_count": 99}, []),  # REGRESSION: accepted
        ({"committed_count": 0}, []),
        ({"abstention_count": 6}, ["R01"]),
        ({"abstention_count": 1}, []),
        ({"abstention_count": 0}, ["R01"]),
        ({"abstention_count": 2}, ["R01", "R01"]),
        ({"abstention_count": 1}, ["R01", "R01"]),
        ({"abstention_count": 1}, ["R99"]),
    ],
)
def test_counters_that_do_not_agree_are_caught(kp, counters, abstained):
    exp, comp = signed_run(kp, **counters)
    assert check_counters(exp, comp, abstained_ids=abstained)
    assert failed_names(full(exp, comp, abstained=abstained)) == {"counters"}


def test_counters_that_agree_pass(kp):
    rep = full(*signed_run(kp, abstention_count=2), abstained=iter(["R04", "R02"]))
    assert rep.complete, rep.failed


def test_abstentions_that_were_not_recounted_are_not_reported_as_checked(kp):
    exp, comp = signed_run(kp, abstention_count=2)
    assert by_name(full(exp, comp, abstained=None), "counters").outcome == "not_checked"
    # A contradiction visible without them is still a failure.
    exp, comp = signed_run(kp, abstention_count=6)
    assert by_name(full(exp, comp, abstained=None), "counters").outcome == "failed"


def test_expected_count_must_match_the_ids_it_lists(kp):
    exp = make_expected()
    exp.expected_ids = exp.expected_ids[:4]
    exp = sign_manifest(exp, kp)
    comp = sign_manifest(make_completion(exp, ids=[i for i, _ in ITEMS]), kp)
    assert "cardinality" in failed_names(full(exp, comp))


def test_an_unknown_merkle_scheme_is_not_compared(kp):
    rep = full(*signed_run(kp, merkle_scheme="legacy-duplicate"))
    assert failed_names(rep) == {"set_integrity"}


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
