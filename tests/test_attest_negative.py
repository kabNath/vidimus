"""Negative cases of attest(), verify() and verify_traces(), and their aggregation helpers.

Each test forges or damages one property of an otherwise valid attestation and checks that
verification names that property, and only fails for that reason.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import vidimus
from vidimus.audit.attest import (
    NOT_PINNED_WARNING,
    _aggregate,
    _judge_agreement,
    attest,
    verify,
    verify_traces,
)
from vidimus.audit.judges import build_judges
from vidimus.audit.keys import KeyPair, generate_keypair
from vidimus.audit.schemas import Attestation, CalibratedMetric, Trace
from vidimus.audit.signing import sign_hex
from vidimus.config import get_config, reset_config


@pytest.fixture(autouse=True)
def fresh_config(tmp_path: Path) -> None:
    reset_config()
    vidimus.init(workspace="neg-ws", judges=["stub:a", "stub:b"], home_dir=tmp_path)


def _record(n: int = 4) -> None:
    @vidimus.audit
    def agent(q: str) -> str:
        return f"a: {q}"

    for i in range(n):
        agent(f"q{i}")


def _window() -> tuple[datetime, datetime]:
    end = datetime.now(timezone.utc) + timedelta(seconds=1)
    return end - timedelta(hours=1), end


def _signed(kp: KeyPair) -> Attestation:
    _record()
    start, end = _window()
    return attest(["hallucination"], start, end, kp, seed=3)


def _resign(att: Attestation, kp: KeyPair, **changes: object) -> Attestation:
    """Apply ``changes`` and sign again with ``kp``: the signature stays valid."""
    changed = att.model_copy(update={**changes, "signature": ""})
    return changed.model_copy(
        update={"signature": sign_hex(kp.private_key, changed.to_signing_payload())}
    )


def _traces(att: Attestation) -> list[Trace]:
    return get_config().store.list_traces(
        workspace=att.workspace, start=att.period_start, end=att.period_end
    )


class TestVerifyFatalIssues:
    def test_valid_attestation_has_no_issue_and_warns_when_not_pinned(self) -> None:
        att = _signed(generate_keypair())
        ok, issues, warnings = verify(att)
        assert ok and issues == []
        assert NOT_PINNED_WARNING in warnings

    @pytest.mark.parametrize("bad_key", ["zz" * 32, "ab" * 31, ""])
    def test_undecodable_public_key_is_rejected_before_any_other_check(self, bad_key: str) -> None:
        att = _signed(generate_keypair()).model_copy(update={"issuer_pubkey": bad_key})
        ok, issues, warnings = verify(att)
        assert not ok
        assert len(issues) == 1 and issues[0].startswith("invalid public key encoding")
        assert warnings == []

    def test_fingerprint_that_does_not_match_the_key_is_fatal_even_if_signed(self) -> None:
        kp = generate_keypair()
        att = _resign(_signed(kp), kp, issuer_pubkey_fingerprint="0" * 64)
        ok, issues, _ = verify(att)
        assert not ok
        assert issues == [
            f"fingerprint mismatch: embedded={'0' * 64}, "
            f"derived={hashlib.sha256(bytes.fromhex(kp.public_key_hex)).hexdigest()}"
        ]

    def test_key_swapped_for_another_valid_key_breaks_the_signature(self) -> None:
        att = _signed(generate_keypair())
        other = generate_keypair()
        att = att.model_copy(
            update={
                "issuer_pubkey": other.public_key_hex,
                "issuer_pubkey_fingerprint": other.fingerprint,
            }
        )
        ok, issues, _ = verify(att)
        assert not ok
        assert issues == ["Ed25519 signature does not verify"]

    def test_signed_point_estimate_outside_its_interval_is_fatal(self) -> None:
        kp = generate_keypair()
        att = _signed(kp)
        m = att.metrics[0]
        bad = CalibratedMetric(
            **{**m.model_dump(), "ci_low": 0.2, "ci_high": 0.3, "point_estimate": 0.9}
        )
        att = _resign(att, kp, metrics=[bad])
        ok, issues, _ = verify(att)
        assert not ok
        assert issues == [f"metric '{m.name}': point estimate 0.9 is outside CI [0.2, 0.3]"]

    def test_pinning_accepts_fingerprint_or_raw_key_case_and_space_insensitively(self) -> None:
        kp = generate_keypair()
        att = _signed(kp)
        for pin in (kp.fingerprint, f"  {kp.fingerprint.upper()} ", kp.public_key_hex.upper()):
            ok, issues, warnings = verify(att, trusted_keys=[pin])
            assert ok, (pin, issues)
            assert NOT_PINNED_WARNING not in warnings

    @pytest.mark.parametrize("pins", [[], ["0" * 64]])
    def test_pinning_rejects_an_empty_or_foreign_trust_list(self, pins: list[str]) -> None:
        kp = generate_keypair()
        ok, issues, warnings = verify(_signed(kp), trusted_keys=pins)
        assert not ok
        assert len(issues) == 1 and "is not in trusted keys" in issues[0]
        assert NOT_PINNED_WARNING not in warnings

    def test_low_judge_agreement_is_a_warning_not_an_issue(self) -> None:
        kp = generate_keypair()
        att = _signed(kp)
        low = CalibratedMetric(**{**att.metrics[0].model_dump(), "judge_agreement": 0.1})
        ok, issues, warnings = verify(_resign(att, kp, metrics=[low]))
        assert ok and issues == []
        assert any("low inter-judge agreement" in w for w in warnings)


class TestVerifyTraces:
    def test_exact_traces_in_any_order_match(self) -> None:
        att = _signed(generate_keypair())
        assert verify_traces(att, list(reversed(_traces(att)))) == []

    def test_empty_trace_list_is_reported(self) -> None:
        att = _signed(generate_keypair())
        issues = verify_traces(att, [])
        assert issues == [f"trace count mismatch: attestation signs {att.trace_count}, 0 provided"]

    def test_duplicated_trace_is_reported_as_duplicate_and_count_mismatch(self) -> None:
        att = _signed(generate_keypair())
        traces = _traces(att)
        issues = verify_traces(att, [*traces, traces[0]])
        assert "duplicate trace_id in provided traces" in issues
        assert any(i.startswith("trace count mismatch") for i in issues)
        assert any(i.startswith("Merkle root mismatch") for i in issues)

    def test_substituted_trace_with_right_count_is_a_root_mismatch(self) -> None:
        att = _signed(generate_keypair())
        traces = _traces(att)
        forged = traces[0].model_copy(update={"output": "something else"})
        issues = verify_traces(att, [forged, *traces[1:]])
        assert len(issues) == 1 and issues[0].startswith("Merkle root mismatch")

    def test_zero_traces_against_zero_count_still_fails(self) -> None:
        att = _signed(generate_keypair()).model_copy(update={"trace_count": 0})
        assert verify_traces(att, []) == ["no traces provided"]


class TestAttestInputs:
    def test_mixed_judge_names_and_instances_are_refused(self) -> None:
        _record()
        start, end = _window()
        kp = generate_keypair()
        (inst,) = build_judges(["stub:x"])
        with pytest.raises(TypeError, match="not a mix"):
            attest(["hallucination"], start, end, kp, judges=["stub:a", inst])  # type: ignore[list-item]
        with pytest.raises(TypeError, match="not a mix"):
            attest(["hallucination"], start, end, kp, judges=[inst, "stub:a"])  # type: ignore[list-item]

    def test_judge_instances_are_used_as_given(self) -> None:
        _record()
        start, end = _window()
        judges = build_judges(["stub:x", "stub:y", "stub:z"])
        att = attest(["hallucination"], start, end, generate_keypair(), judges=judges, seed=1)
        assert att.metrics[0].judges == [j.name for j in judges]
        assert verify(att)[0]

    def test_empty_window_is_refused(self) -> None:
        start, end = _window()
        with pytest.raises(ValueError, match="No traces found"):
            attest(["hallucination"], start, end, generate_keypair())


class TestAggregation:
    def test_binary_majority_with_tie_rounding_up(self) -> None:
        assert _aggregate([1.0, 0.0]) == 1.0
        assert _aggregate([0.0, 0.0, 1.0]) == 0.0

    def test_continuous_median_odd_and_even(self) -> None:
        assert _aggregate([0.9, 0.1, 0.5]) == 0.5
        assert _aggregate([0.2, 0.4, 0.6, 0.8]) == pytest.approx(0.5)

    def test_no_values_aggregate_to_zero(self) -> None:
        assert _aggregate([]) == 0.0

    def test_agreement_needs_two_judges(self) -> None:
        assert _judge_agreement([[0.1, 0.2]]) is None

    def test_continuous_two_judges_use_pearson(self) -> None:
        assert _judge_agreement([[0.1, 0.5, 0.9], [0.2, 0.6, 1.0]]) == pytest.approx(1.0)
        assert _judge_agreement([[0.1, 0.5, 0.9], [0.9, 0.5, 0.1]]) == pytest.approx(-1.0)

    def test_constant_continuous_judges(self) -> None:
        assert _judge_agreement([[0.5, 0.5], [0.5, 0.5]]) == 1.0
        assert _judge_agreement([[0.5, 0.5], [0.3, 0.7]]) == 0.0

    def test_three_continuous_judges_average_pairwise(self) -> None:
        a = [0.1, 0.5, 0.9]
        rev = [0.9, 0.5, 0.1]
        const = [0.4, 0.4, 0.4]
        # pairs: (a, a) = 1, (a, rev) = -1, (a, rev) = -1  ->  mean -1/3
        assert _judge_agreement([a, a, rev]) == pytest.approx(-1 / 3)
        # a constant judge agrees with nobody: (a, a) = 1, (a, const) = 0, (a, const) = 0
        assert _judge_agreement([a, a, const]) == pytest.approx(1 / 3)
