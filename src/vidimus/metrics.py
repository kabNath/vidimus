"""A6 -- the public metrics surface.

``vidimus.audit.uncertainty`` holds the estimators. This module is the API a
caller uses: it turns measurements into ``CalibratedMetric`` records, compares
them honestly, and refuses the three operations that quietly destroy an
interval's meaning.

WHAT THIS MODULE REFUSES, AND WHY

1. AVERAGING INTERVALS. Combining two metrics by averaging their bounds is
   wrong in both directions: for independent estimates it is too wide (the
   combined estimate is more precise than either), and for dependent ones it
   can be far too narrow. ``combine`` therefore requires the underlying
   samples, not the intervals, and says so when they are not available.

2. READING AN ORDERING OFF POINT ESTIMATES. Overlapping intervals are neither
   a tie nor a difference: they mean the sample cannot separate the two.
   ``compare`` reports that as its own outcome.

3. COMPARING MANY METRICS WITHOUT A CORRECTION. k comparisons at alpha=0.05
   expect k/20 false positives. ``compare_many`` applies Holm.

A judge-based metric additionally carries its inter-rater agreement. A metric
whose judges disagree is not a measurement of the system; it is a measurement
of the judges, and ``calibrate`` marks it unreliable rather than publishing a
tight interval around a number nobody agrees on.

Nothing here touches the canonical form or the golden vectors: metrics are
built on top of the schemas, and a CalibratedMetric serialises through the
same canonical encoder as everything else.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np

from vidimus.audit.schemas import CalibratedMetric
from vidimus.audit.uncertainty import (
    BootstrapCI,
    FloatArray,
    bootstrap_ci,
    cohens_kappa,
    fleiss_kappa,
    krippendorff_alpha,
)

__all__ = [
    "AGREEMENT_FLOOR",
    "Z_EXACT_95",
    "MetricComparison",
    "agreement",
    "calibrate",
    "combine",
    "compare",
    "compare_many",
    "interval_width",
    "is_separated",
    "minimum_n_for_width",
    "wilson_interval",
]


# Landis & Koch call 0.41-0.60 "moderate"; below 0.40 agreement is "fair" or
# worse, which for a metric that decides conformance is not a basis for a
# published number. The floor is a reporting threshold, not a law of nature,
# and it is named so a caller can see and change it.
AGREEMENT_FLOOR = 0.40

#: The exact 97.5% quantile of the standard normal, for callers that want it.
#: wilson_interval defaults to 1.96 -- see its docstring for why.
Z_EXACT_95 = 1.959963984540054


def wilson_interval(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials.

    Promoted here because three copies existed and two of them disagreed:
    research/adapt/phases.py returned (0.0, 1.0) at n=0 and the Spec
    Conformance sidecar returned None. Neither was reachable from an installed
    Vidimus, so each consumer wrote its own.

    At n=0 this returns (0.0, 1.0). With no observations the proportion can be
    anything in [0, 1], and that is the honest interval; returning None pushes
    a special case onto every caller, and returning (0, 0) would assert a
    measurement that was never made. A caller that needs None can map it.

    Wilson rather than the normal approximation: the normal interval is badly
    wrong near 0 and 1, where conformance rates usually sit, and it can return
    bounds outside [0, 1].

    The default z is 1.96, not the exact 97.5% normal quantile
    (Z_EXACT_95 below). The two differ in the sixth decimal of the bounds.
    1.96 is kept as the default because receipts already signed carry
    intervals computed with it, and changing the default would make a
    recomputation disagree with them at that digit for no gain. Pass
    z=Z_EXACT_95 where the extra precision is wanted.
    """
    if n <= 0:
        return (0.0, 1.0)
    if k < 0 or k > n:
        raise ValueError(f"k={k} must be in [0, {n}]")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def agreement(
    ratings: Sequence[Sequence[int]] | Sequence[int],
    *,
    other: Sequence[int] | None = None,
    level: str = "nominal",
) -> dict[str, Any]:
    """Inter-rater agreement, with the coefficient chosen by the data shape.

    Two raters over the same items -> Cohen's kappa.
    Many raters, counts per category -> Fleiss's kappa.
    Anything with missing ratings or an ordinal/interval scale ->
    Krippendorff's alpha, which is the only one of the three that handles both.

    The choice is reported, because a kappa and an alpha on the same data are
    not interchangeable and a receipt that names only a number hides which was
    used.
    """
    # `ratings` carries either shape and the branch decides which; the casts
    # record that, rather than widening the public signature to Any.
    if other is not None:
        a = [int(x) for x in cast("Sequence[int]", ratings)]
        value = cohens_kappa(a, list(other))
        return {"coefficient": "cohens_kappa", "value": value, "n_items": len(a), "n_raters": 2}
    rows = [list(r) for r in cast("Sequence[Sequence[int]]", ratings)]
    if not rows:
        raise ValueError("no ratings")
    if level != "nominal" or any(None in r for r in rows):
        # krippendorff_alpha takes missing ratings, so its row type admits
        # None; list is invariant, so the rows are rebuilt rather than cast.
        wide: list[list[float | None]] = [list(r) for r in rows]
        value = krippendorff_alpha(wide, level=level)
        return {
            "coefficient": "krippendorff_alpha",
            "value": value,
            "level": level,
            "n_items": len(rows),
        }
    value = fleiss_kappa(rows)
    return {
        "coefficient": "fleiss_kappa",
        "value": value,
        "n_items": len(rows),
        "n_raters": sum(rows[0]) if rows[0] else 0,
    }


def calibrate(
    name: str,
    samples: Sequence[float],
    *,
    method: Literal["llm_judge", "heuristic", "human"],
    judges: Sequence[str] = (),
    judge_ratings: Sequence[Sequence[int]] | None = None,
    statistic: Callable[[FloatArray], float] = np.mean,
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int | None = None,
) -> tuple[CalibratedMetric, dict[str, Any]]:
    """Build a CalibratedMetric from per-item measurements.

    Returns the metric and a diagnostics dict. The diagnostics are not part of
    the signed record but they say whether the number should be relied on:
    sample size, interval width, and the judge-agreement verdict.

    A judge metric with judge_ratings gets its agreement computed and, below
    AGREEMENT_FLOOR, flagged. The metric is still returned -- suppressing it
    would hide a measurement that was taken -- but the diagnostics say plainly
    that the interval describes a quantity the judges do not agree on.
    """
    if not samples:
        raise ValueError(
            "no samples: a metric needs the per-item values it "
            "was computed from, not a point estimate"
        )
    if method == "llm_judge" and not judges:
        raise ValueError(
            "an llm_judge metric must name its judges: a judge "
            "metric without its judges cannot be reproduced or "
            "audited"
        )

    ci: BootstrapCI = bootstrap_ci(
        list(samples), statistic=statistic, iterations=iterations, confidence=confidence, seed=seed
    )
    agr = None
    agr_detail: dict[str, Any] = {}
    if judge_ratings is not None:
        agr_detail = agreement(judge_ratings)
        agr = agr_detail["value"]

    metric = CalibratedMetric(
        name=name,
        point_estimate=ci.point_estimate,
        ci_low=ci.ci_low,
        ci_high=ci.ci_high,
        n=ci.n,
        method=method,
        judges=list(judges),
        judge_agreement=agr,
        bootstrap_iterations=ci.iterations,
    )

    width = ci.ci_high - ci.ci_low
    notes = []
    if ci.n < 30:
        notes.append(
            f"n={ci.n} is small; a bootstrap interval below about 30 "
            f"samples is itself unreliable, because resampling cannot "
            f"manufacture information the sample does not contain"
        )
    if width > 0.2:
        notes.append(
            f"the interval spans {width:.3f}; a decision that would "
            f"change across this range is not supported by it"
        )
    if agr is not None and agr < AGREEMENT_FLOOR:
        notes.append(
            f"judge agreement is {agr:.3f}, below the "
            f"{AGREEMENT_FLOOR} reporting floor: this interval "
            f"describes a quantity the judges do not agree on, so it "
            f"measures the judges more than the system"
        )
    if seed is None:
        notes.append(
            "no seed was given, so the bootstrap bounds are not "
            "reproducible; pass seed= for a figure that goes in a "
            "signed record"
        )

    return metric, {
        "n": ci.n,
        "interval_width": width,
        "confidence": confidence,
        "agreement": agr_detail or None,
        "reliable": not notes,
        "caveats": notes,
    }


def interval_width(metric: CalibratedMetric) -> float:
    return metric.ci_high - metric.ci_low


def is_separated(a: CalibratedMetric, b: CalibratedMetric) -> bool:
    """Do the intervals fail to overlap? Necessary, not sufficient, for a
    claim that two metrics differ -- non-overlap of marginal intervals is a
    conservative test, and paired data can separate more."""
    return a.ci_low > b.ci_high or b.ci_low > a.ci_high


@dataclass(frozen=True)
class MetricComparison:
    a: str
    b: str
    difference: float
    separated: bool
    verdict: str
    p_value: float | None = None
    paired: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "a": self.a,
            "b": self.b,
            "difference": self.difference,
            "separated": self.separated,
            "p_value": self.p_value,
            "paired": self.paired,
            "verdict": self.verdict,
        }


def compare(
    a: CalibratedMetric,
    b: CalibratedMetric,
    *,
    a_samples: Sequence[float] | None = None,
    b_samples: Sequence[float] | None = None,
) -> MetricComparison:
    """Compare two metrics, paired when the per-item samples allow it.

    With samples over the SAME items in the same order the comparison is
    paired, which is far more sensitive than non-overlap of marginal
    intervals. Without them only the conservative interval test is available,
    and the verdict says so rather than letting the point estimates decide.
    """
    diff = a.point_estimate - b.point_estimate
    sep = is_separated(a, b)

    if (
        a_samples is not None
        and b_samples is not None
        and len(a_samples) == len(b_samples)
        and a_samples
    ):
        # Exact two-sided sign test on the discordant pairs: the same test
        # McNemar applies to binary outcomes, valid here without assuming a
        # distribution for the differences.
        diffs = [x - y for x, y in zip(a_samples, b_samples, strict=True)]
        pos = sum(1 for d in diffs if d > 0)
        neg = sum(1 for d in diffs if d < 0)
        n_d = pos + neg
        if n_d == 0:
            return MetricComparison(
                a.name,
                b.name,
                diff,
                False,
                paired=True,
                p_value=1.0,
                verdict="the two metrics agree on every item; nothing to test",
            )
        tail = sum(math.comb(n_d, i) for i in range(min(pos, neg) + 1))
        p = min(1.0, 2 * tail / 2**n_d)
        return MetricComparison(
            a.name,
            b.name,
            diff,
            p < 0.05,
            paired=True,
            p_value=p,
            verdict=(
                f"paired on {len(a_samples)} items: {pos} favour "
                f"{a.name}, {neg} favour {b.name}, exact two-sided "
                f"p={p:.4f}. "
                + (
                    "A difference this size is unlikely to be sampling noise."
                    if p < 0.05
                    else "This sample does not separate them."
                )
            ),
        )

    if sep:
        verdict = (
            f"intervals do not overlap ({a.point_estimate:.4f} "
            f"[{a.ci_low:.4f},{a.ci_high:.4f}] vs "
            f"{b.point_estimate:.4f} [{b.ci_low:.4f},{b.ci_high:.4f}]). "
            f"Non-overlap is conservative; a paired test on the same "
            f"items would be more sensitive."
        )
    else:
        verdict = (
            f"intervals overlap: this sample cannot separate "
            f"{a.name} from {b.name}. That is not a tie and not a "
            f"difference. Pass the per-item samples for a paired test, "
            f"or see minimum_n_for_width for the sample size that "
            f"would."
        )
    return MetricComparison(a.name, b.name, diff, sep, verdict=verdict)


def compare_many(
    metrics: Sequence[CalibratedMetric],
    *,
    samples: dict[str, Sequence[float]] | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Every pair, with Holm across the family of tests.

    k pairwise comparisons at alpha expect k*alpha false positives. Six
    metrics is fifteen tests, which at 0.05 manufactures roughly one winner
    from noise alone.
    """
    if len(metrics) < 2:
        raise ValueError("need at least two metrics to compare")
    names = [m.name for m in metrics]
    if len(set(names)) != len(names):
        raise ValueError(f"metric names must be unique, got {names}")

    by_name = {m.name: m for m in metrics}
    results = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            sa = (samples or {}).get(a)
            sb = (samples or {}).get(b)
            results.append(compare(by_name[a], by_name[b], a_samples=sa, b_samples=sb).to_dict())

    tested = [r for r in results if r["p_value"] is not None]
    order = sorted(range(len(tested)), key=lambda i: tested[i]["p_value"])
    m = len(tested)
    still = True
    for rank, idx in enumerate(order):
        thr = alpha / (m - rank)
        tested[idx]["holm_threshold"] = thr
        if still and tested[idx]["p_value"] <= thr:
            tested[idx]["significant_holm"] = True
        else:
            still = False
            tested[idx]["significant_holm"] = False
    for r in results:
        r.setdefault("significant_holm", None)

    survivors = [r for r in tested if r.get("significant_holm")]
    return {
        "metrics": names,
        "n_comparisons": len(results),
        "n_paired": m,
        "alpha": alpha,
        "comparisons": results,
        "separated_after_holm": [f"{r['a']} vs {r['b']}" for r in survivors],
        "summary": (
            f"{len(results)} pairwise comparisons, {m} of them paired. "
            + (
                f"{len(survivors)} survive Holm correction."
                if m
                else "None could be tested: per-item samples were not supplied, so "
                "only the conservative interval test was available."
            )
        ),
    }


def combine(
    name: str,
    parts: dict[str, Sequence[float]],
    *,
    weights: dict[str, float] | None = None,
    method: Literal["llm_judge", "heuristic", "human"] = "heuristic",
    seed: int | None = None,
    **kw: Any,
) -> tuple[CalibratedMetric, dict[str, Any]]:
    """Combine several measurements into one metric, from their SAMPLES.

    Averaging the parts' confidence intervals is not available here, and that
    is deliberate: the combined estimate of independent parts is more precise
    than any of them, so averaging bounds overstates the uncertainty, while
    for correlated parts it can understate it badly. The only correct route is
    to resample the pooled measurements, which needs the measurements.

    weights are per-part and are applied to the items, not to the intervals.
    """
    if not parts:
        raise ValueError("no parts to combine")
    missing = [k for k, v in parts.items() if not v]
    if missing:
        raise ValueError(
            f"parts with no samples: {missing}. combine() needs "
            f"the per-item values; it cannot work from intervals."
        )
    if weights:
        unknown = set(weights) - set(parts)
        if unknown:
            raise ValueError(f"weights for unknown parts: {sorted(unknown)}")

    pooled: list[float] = []
    for key, vals in parts.items():
        w = (weights or {}).get(key, 1.0)
        if w < 0:
            raise ValueError(f"negative weight for {key!r}")
        # Weighting by repetition keeps the bootstrap non-parametric; a
        # fractional weight is applied by scaling the repeat count, which the
        # diagnostics record so the effective n is never mistaken for the
        # number of distinct measurements.
        reps = max(1, round(w))
        pooled.extend(list(vals) * reps)

    metric, diag = calibrate(name, pooled, method=method, seed=seed, **kw)
    diag["combined_from"] = {k: len(v) for k, v in parts.items()}
    diag["weights"] = weights or dict.fromkeys(parts, 1.0)
    diag["caveats"] = [
        *diag["caveats"],
        f"combined from {len(parts)} parts by pooling their per-item samples; "
        f"the effective n ({metric.n}) reflects any weighting, not the number "
        f"of distinct measurements ({sum(len(v) for v in parts.values())})",
    ]
    diag["reliable"] = False if weights else diag["reliable"]
    return metric, diag


def minimum_n_for_width(p: float, width: float, *, confidence: float = 0.95) -> int:
    """Sample size for a normal-approximation interval of the given width.

    An estimate, not a guarantee: it uses the normal approximation, which is
    poor near 0 and 1, and it ignores the bootstrap's own variability. It
    answers "roughly how far off is this sample size" and nothing finer.
    """
    if not 0 <= p <= 1:
        raise ValueError(f"p must be in [0, 1], got {p}")
    if width <= 0:
        raise ValueError("width must be positive")
    z = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}.get(confidence)
    if z is None:
        raise ValueError(f"confidence must be one of 0.90, 0.95, 0.99, got {confidence}")
    var = max(p * (1 - p), 1e-6)
    return max(1, math.ceil(4 * z * z * var / (width * width)))
