"""A6 -- the metrics and service surfaces.

The tests assert the refusals, because the refusals are what make the modules
worth having: anyone can average two intervals, and the result is wrong.
"""

import pytest

from vidimus.audit.schemas import CalibratedMetric
from vidimus.metrics import (AGREEMENT_FLOOR, agreement, calibrate, combine,
                             compare, compare_many, interval_width,
                             is_separated, minimum_n_for_width)
from vidimus.service import (ServiceConfig, build_envelope, require_token,
                             service_info)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def test_a_metric_needs_its_per_item_samples():
    with pytest.raises(ValueError, match="not a point estimate"):
        calibrate("x", [], method="heuristic")


def test_a_judge_metric_must_name_its_judges():
    """A judge metric without its judges cannot be reproduced or audited."""
    with pytest.raises(ValueError, match="must name its judges"):
        calibrate("x", [1, 0, 1], method="llm_judge")


def test_small_n_and_wide_intervals_are_flagged():
    m, d = calibrate("r", [1, 0, 1, 0, 1], method="heuristic", seed=0)
    assert d["reliable"] is False
    assert any("n=5 is small" in c for c in d["caveats"])
    assert any("interval spans" in c for c in d["caveats"])


def test_an_unseeded_bootstrap_is_flagged_as_irreproducible():
    _, d = calibrate("r", [1, 0] * 60, method="heuristic")
    assert any("not reproducible" in c for c in d["caveats"])


def test_low_judge_agreement_says_it_measures_the_judges():
    ratings = [[2, 1], [1, 2], [2, 1], [1, 2], [2, 1], [1, 2]]  # near-total disagreement
    m, d = calibrate("j", [1, 0] * 30, method="llm_judge", judges=["a", "b"],
                     judge_ratings=ratings, seed=0)
    assert m.judge_agreement is not None
    assert m.judge_agreement < AGREEMENT_FLOOR
    assert any("measures the judges" in c for c in d["caveats"])


def test_agreement_reports_which_coefficient_it_used():
    """A kappa and an alpha on the same data are not interchangeable."""
    two = agreement([1, 0, 1, 1, 0], other=[1, 0, 1, 0, 0])
    assert two["coefficient"] == "cohens_kappa"
    many = agreement([[2, 1], [3, 0], [1, 2]])
    assert many["coefficient"] == "fleiss_kappa"
    ordinal = agreement([[1, 2], [2, 3], [3, 3]], level="ordinal")
    assert ordinal["coefficient"] == "krippendorff_alpha"


def test_agreement_refuses_empty_ratings():
    with pytest.raises(ValueError, match="no ratings"):
        agreement([])


def test_overlapping_intervals_are_neither_a_tie_nor_a_difference():
    a, _ = calibrate("a", [1, 0] * 50, method="heuristic", seed=1)
    b, _ = calibrate("b", [1] * 55 + [0] * 45, method="heuristic", seed=1)
    c = compare(a, b)
    assert c.separated is False
    assert "cannot separate" in c.verdict
    assert "not a tie and not a difference" in c.verdict


def test_paired_comparison_is_more_sensitive_than_intervals():
    sa = [1, 0] * 50
    sb = [1] * 60 + [0] * 40
    a, _ = calibrate("a", sa, method="heuristic", seed=1)
    b, _ = calibrate("b", sb, method="heuristic", seed=1)
    unpaired = compare(a, b)
    paired = compare(a, b, a_samples=sa, b_samples=sb)
    assert paired.paired is True and paired.p_value is not None
    assert unpaired.paired is False and unpaired.p_value is None


def test_identical_samples_test_nothing():
    s = [1, 0, 1, 1] * 25
    a, _ = calibrate("a", s, method="heuristic", seed=1)
    b, _ = calibrate("b", list(s), method="heuristic", seed=1)
    c = compare(a, b, a_samples=s, b_samples=list(s))
    assert c.p_value == 1.0
    assert "agree on every item" in c.verdict


def test_combine_refuses_to_work_from_intervals():
    """Averaging bounds is wrong in both directions: too wide for independent
    parts, potentially far too narrow for correlated ones."""
    with pytest.raises(ValueError, match="needs the per-item values"):
        combine("total", {"part_a": []})
    with pytest.raises(ValueError, match="no parts"):
        combine("total", {})


def test_combine_records_the_effective_n_against_the_real_one():
    m, d = combine("total", {"a": [1, 0] * 20, "b": [1] * 30},
                   weights={"a": 2.0, "b": 1.0}, seed=0)
    assert d["combined_from"] == {"a": 40, "b": 30}
    assert m.n == 110  # 40*2 + 30
    assert any("effective n" in c for c in d["caveats"])
    assert d["reliable"] is False


def test_combine_rejects_unknown_or_negative_weights():
    with pytest.raises(ValueError, match="unknown parts"):
        combine("t", {"a": [1, 0]}, weights={"z": 1.0})
    with pytest.raises(ValueError, match="negative weight"):
        combine("t", {"a": [1, 0]}, weights={"a": -1.0})


def test_compare_many_applies_holm_across_the_family():
    """Six metrics is fifteen tests; at alpha=0.05 that manufactures a winner."""
    import random
    rng = random.Random(0)
    samples = {f"m{i}": [1 if rng.random() < 0.4 else 0 for _ in range(200)]
               for i in range(6)}
    metrics = [calibrate(n, s, method="heuristic", seed=0)[0]
               for n, s in samples.items()]
    out = compare_many(metrics, samples=samples)
    assert out["n_comparisons"] == 15
    assert out["n_paired"] == 15
    assert out["separated_after_holm"] == []


def test_compare_many_without_samples_says_nothing_could_be_tested():
    metrics = [calibrate(n, [1, 0] * 50, method="heuristic", seed=0)[0]
               for n in ("a", "b")]
    out = compare_many(metrics)
    assert out["n_paired"] == 0
    assert "only the conservative interval test" in out["summary"]


def test_compare_many_needs_unique_names_and_two_metrics():
    m, _ = calibrate("same", [1, 0] * 10, method="heuristic", seed=0)
    with pytest.raises(ValueError, match="at least two"):
        compare_many([m])
    with pytest.raises(ValueError, match="unique"):
        compare_many([m, m])


def test_minimum_n_is_labelled_an_estimate_and_validates_inputs():
    assert minimum_n_for_width(0.5, 0.1) > minimum_n_for_width(0.5, 0.2)
    with pytest.raises(ValueError, match=r"p must be in"):
        minimum_n_for_width(1.5, 0.1)
    with pytest.raises(ValueError, match="width must be positive"):
        minimum_n_for_width(0.5, 0)
    with pytest.raises(ValueError, match="confidence must be"):
        minimum_n_for_width(0.5, 0.1, confidence=0.80)


# ---------------------------------------------------------------------------
# service
# ---------------------------------------------------------------------------
def test_auth_is_required_unless_opened_explicitly(monkeypatch):
    monkeypatch.delenv("VIDIMUS_SERVICE_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="never inferred from a missing"):
        ServiceConfig().validate()
    ServiceConfig(allow_unauthenticated=True).validate()  # explicit: allowed


def test_a_short_token_is_refused():
    with pytest.raises(RuntimeError, match="guessable"):
        ServiceConfig(token="short").validate()


def test_health_shows_that_a_service_is_open():
    info = service_info(ServiceConfig(allow_unauthenticated=True))
    assert info["open_by_configuration"] is True
    assert "allow_unauthenticated=True" in info["note"]


def test_token_comparison_is_constant_time():
    """A byte-by-byte comparison leaks the token prefix through timing."""
    import inspect
    from vidimus import service
    assert "hmac.compare_digest" in inspect.getsource(service.require_token)


def test_an_open_service_lets_calls_through_without_a_token():
    check = require_token(ServiceConfig(allow_unauthenticated=True))
    assert check(None) is None


def test_a_signed_response_must_state_its_scope():
    """A signature with no stated scope invites integrity to be read as a
    verdict on correctness."""
    with pytest.raises(ValueError, match="what it attests and what it does not"):
        build_envelope(assessment={"verdict": "conforms"},
                       attests=[], does_not_attest=[],
                       signature={"sig": "..."})


def test_the_envelope_keeps_integrity_and_assessment_apart():
    env = build_envelope(
        assessment={"verdict": "conforms", "confidence": 0.8},
        attests=["this conclusion was reached by this pipeline"],
        does_not_attest=["that the implementation is standards-compliant"],
        signature={"sig": "abc"}, key_id="k1", verified=True)
    assert set(env) >= {"assessment", "integrity", "signature", "issued_at"}
    assert env["assessment"]["verdict"] == "conforms"
    assert "verdict" not in env["integrity"]
    dna = env["integrity"]["does_not_attest"]
    assert any("factually correct" in d for d in dna)
    assert any("whose key this is" in d for d in dna)


def test_an_unsigned_envelope_needs_no_scope():
    env = build_envelope(assessment={"x": 1}, attests=[], does_not_attest=[])
    assert env["integrity"]["signed"] is False
    assert "signature" not in env
