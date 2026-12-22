"""A8 -- budget allocation and federated attestation.

Both modules exist to say when something cannot be done: when no affordable
sample reaches a width, when more sampling cannot change a decision, and when
a federation is too small or too correlated for its aggregate to mean anything.
"""

import math

import pytest

from vidimus.metrics import calibrate
from vidimus.federate import (MIN_PARTIES, Contribution, aggregate,
                              check_privacy_floor, diversity)
from vidimus.optimize import (Stratum, compare_allocations, neyman_allocation,
                              plan_for_width, proportional_allocation,
                              value_of_information)


# ---------------------------------------------------------------------------
# optimize
# ---------------------------------------------------------------------------
def test_a_stratum_must_be_non_empty_and_have_a_valid_spread():
    with pytest.raises(ValueError, match="has size 0"):
        Stratum("a", 0)
    with pytest.raises(ValueError, match="negative sd"):
        Stratum("a", 10, sd=-1)


def test_allocation_sums_exactly_to_the_requested_total():
    """Rounding each share independently does not sum to the total, which
    matters when a receipt states a sample size."""
    strata = [Stratum("a", 100), Stratum("b", 33), Stratum("c", 7)]
    for total in (10, 37, 99, 140):
        alloc = proportional_allocation(strata, total)
        assert alloc.total == total, (total, alloc.per_stratum)
        assert sum(alloc.per_stratum.values()) == total


def test_allocation_never_exceeds_a_stratum_population():
    strata = [Stratum("small", 3), Stratum("big", 1000)]
    alloc = proportional_allocation(strata, 500)
    assert alloc.per_stratum["small"] <= 3


def test_neyman_refuses_to_run_on_guessed_spreads():
    """A guessed S_h presented as optimal carries false precision."""
    strata = [Stratum("a", 100), Stratum("b", 100, sd=0.2)]
    with pytest.raises(ValueError, match="guessed spread does not produce"):
        neyman_allocation(strata, 50)


def test_neyman_beats_proportional_when_spreads_differ():
    strata = [Stratum("quiet", 500, sd=0.05, sd_source="pilot"),
              Stratum("noisy", 500, sd=0.50, sd_source="pilot")]
    prop = proportional_allocation(strata, 100)
    ney = neyman_allocation(strata, 100)
    assert ney.expected_variance < prop.expected_variance
    assert ney.per_stratum["noisy"] > ney.per_stratum["quiet"]


def test_neyman_offers_nothing_when_spreads_are_equal():
    strata = [Stratum("a", 400, sd=0.3, sd_source="pilot"),
              Stratum("b", 400, sd=0.3, sd_source="pilot")]
    cmp = compare_allocations(strata, 80)
    assert cmp["variance_reduction"] == pytest.approx(0.0, abs=1e-6)
    assert "no gain" in cmp["summary"]


def test_a_stratum_with_no_sample_makes_the_estimate_undefined():
    """Reporting a finite variance for an allocation that samples none of a
    stratum would hide that the overall mean cannot be estimated."""
    strata = [Stratum("tiny", 1), Stratum("huge", 10_000)]
    alloc = proportional_allocation(strata, 2)
    if alloc.per_stratum["tiny"] == 0:
        assert math.isinf(alloc.expected_variance)
        assert any("receiving no sample" in n for n in alloc.notes)


def test_compare_reports_why_neyman_is_unavailable():
    strata = [Stratum("a", 10), Stratum("b", 10)]
    cmp = compare_allocations(strata, 5)
    assert cmp["neyman"] is None
    assert "measured spreads" in cmp["summary"]
    assert cmp["recommended"] == "proportional"


def test_an_unreachable_width_is_reported_as_unreachable():
    """Returning the population size would let a caller assume the width was
    met."""
    out = plan_for_width(population=50, target_width=0.02)
    assert out["achievable"] is False
    assert "Sampling cannot reach this width" in out["note"]
    assert out["required_n"] > 50


def test_a_reachable_width_reports_the_fraction_and_its_caveat():
    out = plan_for_width(population=100_000, target_width=0.05)
    assert out["achievable"] is True
    assert 0 < out["fraction"] < 1
    assert "Normal approximation" in out["note"]


def test_plan_validates_its_inputs():
    with pytest.raises(ValueError, match="population must be positive"):
        plan_for_width(0, 0.1)
    with pytest.raises(ValueError, match="target_width must be in"):
        plan_for_width(100, 0)
    with pytest.raises(ValueError, match="confidence must be"):
        plan_for_width(100, 0.1, confidence=0.5)


def test_more_sampling_is_refused_when_it_cannot_change_the_decision():
    """The cheapest audit is the one not run."""
    out = value_of_information(current_width=0.04, threshold_distance=0.20,
                               current_n=200)
    assert out["more_sampling_can_change_the_decision"] is False
    assert "Spend the budget elsewhere" in out["note"]


def test_a_decision_near_the_threshold_reports_the_quadratic_cost():
    out = value_of_information(current_width=0.20, threshold_distance=0.02,
                               current_n=200, cost_per_item=0.5)
    assert out["more_sampling_can_change_the_decision"] is True
    assert out["approximate_items_needed"] > 200
    assert out["estimated_cost"] is not None
    assert "quadratic" in out["note"]


# ---------------------------------------------------------------------------
# federate
# ---------------------------------------------------------------------------
def _contrib(party, samples, *, judges=("judge-a",), method="llm_judge",
             key=None):
    m, _ = calibrate(f"m-{party}", samples, method=method,
                     judges=list(judges) if method == "llm_judge" else [],
                     seed=0)
    return Contribution(party=party, metric=m, key_id=key or f"k-{party}",
                        judges=tuple(judges), method=method)


def test_a_party_without_a_sample_size_cannot_be_weighted():
    """Weighting parties equally lets a 10-item audit outvote a 10,000-item one."""
    class Bare:
        n = 0
        point_estimate = 0.5
        ci_low = 0.4
        ci_high = 0.6
    with pytest.raises(ValueError, match="cannot be weighted"):
        Contribution(party="p", metric=Bare(), key_id="k")


def test_a_federation_below_the_floor_is_refused():
    """With k parties, the aggregate plus k-1 contributions recovers the last."""
    two = [_contrib("a", [1, 0] * 50), _contrib("b", [1] * 60 + [0] * 40)]
    with pytest.raises(ValueError, match=f"below the {MIN_PARTIES}-party floor"):
        check_privacy_floor(two)
    with pytest.raises(ValueError, match="recovers the last one"):
        aggregate("rate", two)


def test_a_party_counted_twice_is_refused():
    c = _contrib("a", [1, 0] * 50)
    with pytest.raises(ValueError, match="counted twice"):
        check_privacy_floor([c, c, _contrib("b", [1, 0] * 50)])


def test_identical_judges_are_reported_as_one_opinion():
    cs = [_contrib(p, [1, 0] * 50, judges=("same-judge",)) for p in "abc"]
    d = diversity(cs)
    assert d["independent_enough_to_corroborate"] is False
    assert "one opinion with 3 signatures" in d["note"]


def test_shared_judges_are_named_even_when_sets_differ():
    cs = [_contrib("a", [1, 0] * 50, judges=("x", "y")),
          _contrib("b", [1, 0] * 50, judges=("x", "z")),
          _contrib("c", [1, 0] * 50, judges=("x", "w"))]
    d = diversity(cs)
    assert d["shared_judges"] == ["x"]
    assert "correlated to that extent" in d["note"]


def test_the_aggregate_does_not_average_intervals():
    """The error vidimus.metrics refuses locally is no more correct here."""
    cs = [_contrib("a", [1] * 40 + [0] * 60),
          _contrib("b", [1] * 45 + [0] * 55),
          _contrib("c", [1] * 42 + [0] * 58)]
    res = aggregate("rate", cs)
    mean_low = sum(c.metric.ci_low for c in cs) / 3
    mean_high = sum(c.metric.ci_high for c in cs) / 3
    # pooling variances gives a NARROWER interval than averaging the bounds
    assert (res.ci_high - res.ci_low) < (mean_high - mean_low)
    assert res.total_n == 300


def test_the_independence_assumption_is_written_into_the_result():
    cs = [_contrib(p, [1] * 40 + [0] * 60) for p in "abc"]
    res = aggregate("rate", cs)
    assert any("INDEPENDENT" in a for a in res.assumptions)
    assert any("too narrow" in a for a in res.assumptions)


def test_dropping_independence_widens_the_interval():
    cs = [_contrib(p, [1] * 40 + [0] * 60) for p in "abc"]
    indep = aggregate("rate", cs, assume_independent=True)
    worst = aggregate("rate", cs, assume_independent=False)
    assert (worst.ci_high - worst.ci_low) > (indep.ci_high - indep.ci_low)
    assert any("worst case" in a for a in worst.assumptions)


def test_high_heterogeneity_says_one_figure_misrepresents_everyone():
    cs = [_contrib("a", [1] * 5 + [0] * 95),
          _contrib("b", [1] * 50 + [0] * 50),
          _contrib("c", [1] * 95 + [0] * 5)]
    res = aggregate("rate", cs)
    assert res.heterogeneity > 2.0
    assert "misrepresents all of them" in res.summary


def test_the_scope_separates_what_a_signature_can_and_cannot_confirm():
    cs = [_contrib(p, [1] * 40 + [0] * 60) for p in "abc"]
    res = aggregate("rate", cs).to_dict()
    joined = " ".join(res["scope"])
    assert "WHICH figures were combined" in joined
    assert "cannot confirm that any party measured honestly" in joined
    assert "not corroboration" in joined


def test_empty_federation_is_refused():
    with pytest.raises(ValueError, match="no contributions"):
        aggregate("rate", [])
