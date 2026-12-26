"""A8 -- federated attestation across parties that do not share traces.

Several organisations each audit their own deployment and want a joint figure
without handing over the traces behind it. That is the federated-averaging
shape, and this module reuses it, but an audit changes what the aggregate is
allowed to claim.

THREE THINGS FEDERATION DOES NOT GIVE YOU, EACH ENFORCED HERE.

1. AGREEMENT IS NOT EVIDENCE. Ten parties running the same judge model on
   similar data will agree, and their agreement measures the shared judge, not
   the systems. `aggregate` records the diversity of judges and methods and
   refuses the word "corroborated" when they are identical: correlated
   parties are one party with more signatures.

2. AN AVERAGE OF INTERVALS IS NOT AN INTERVAL. The same error vidimus.metrics
   refuses locally. Here the samples genuinely cannot be pooled, so the
   aggregate is computed by combining VARIANCES under a stated independence
   assumption, and the assumption is written into the result. Where the
   parties are not independent the combined interval is too narrow, and the
   result says by how much it would need to widen.

3. A SMALL FEDERATION LEAKS. With k parties, any party that knows the
   aggregate and k-2 of the contributions recovers the last one. Below
   MIN_PARTIES the aggregate is refused, because an audit that exposes a
   participant's figures is worse than no aggregate.

WHAT IS SIGNED. Each contribution is a signed CalibratedMetric plus the
party's key id. The aggregate is signed over the contributions' digests, so a
verifier can check that these are the figures that were combined. It cannot
check that any party measured honestly, and `scope` says so.
"""

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MIN_PARTIES",
    "Contribution",
    "FederatedResult",
    "aggregate",
    "check_privacy_floor",
    "diversity",
]


# Below three parties the aggregate plus one contribution reveals the other.
# Three is the floor at which a single curious participant cannot subtract its
# way to a neighbour's figure; it is not anonymity, and the docstring says so.
MIN_PARTIES = 3


@dataclass(frozen=True)
class Contribution:
    """One party's measurement, as it arrives.

    `n` is the party's sample size, used to weight the aggregate. A party that
    reports no n cannot be weighted and is refused: weighting every party
    equally would let a 10-item audit outvote a 10,000-item one.
    """

    party: str
    metric: Any  # vidimus.audit.schemas.CalibratedMetric
    key_id: str
    judges: tuple[str, ...] = ()
    method: str = "heuristic"

    def __post_init__(self) -> None:
        n = getattr(self.metric, "n", None)
        if not n or n <= 0:
            raise ValueError(
                f"party {self.party!r} reports no sample size; it cannot be "
                f"weighted, and weighting parties equally lets a 10-item audit "
                f"outvote a 10,000-item one."
            )
        lo = getattr(self.metric, "ci_low", None)
        hi = getattr(self.metric, "ci_high", None)
        if lo is None or hi is None or hi < lo:
            raise ValueError(f"party {self.party!r} reports no usable interval")


def check_privacy_floor(contributions: Sequence[Contribution]) -> None:
    """Refuse an aggregate small enough to invert."""
    parties = {c.party for c in contributions}
    if len(parties) < len(contributions):
        dupes = [p for p in parties if sum(1 for c in contributions if c.party == p) > 1]
        raise ValueError(
            f"duplicate contributions from {sorted(dupes)}: a party counted twice is weighted twice"
        )
    if len(parties) < MIN_PARTIES:
        raise ValueError(
            f"{len(parties)} parties is below the {MIN_PARTIES}-party floor. "
            f"With k parties, anyone holding the aggregate and k-1 "
            f"contributions recovers the last one exactly, so a smaller "
            f"federation publishes its participants' figures. Add parties, or "
            f"publish the contributions openly and drop the pretence of "
            f"aggregation."
        )


def diversity(contributions: Sequence[Contribution]) -> dict[str, Any]:
    """How independent are these parties, really?

    Shared judges are the common failure: a federation whose members all call
    the same model has one opinion and several signatures.
    """
    judge_sets = [frozenset(c.judges) for c in contributions]
    methods = {c.method for c in contributions}
    keys = {c.key_id for c in contributions}
    all_judges = set().union(*judge_sets) if judge_sets else set()
    shared = (
        set.intersection(*[set(j) for j in judge_sets]) if judge_sets and all(judge_sets) else set()
    )

    identical_judges = len(set(judge_sets)) == 1 and bool(all_judges)
    return {
        "parties": len(contributions),
        "distinct_judge_sets": len(set(judge_sets)),
        "distinct_methods": sorted(methods),
        "distinct_keys": len(keys),
        "shared_judges": sorted(shared),
        "independent_enough_to_corroborate": not identical_judges and len(methods) > 1,
        "note": (
            "every party uses the same judges: their agreement measures the "
            "judges, not the systems. This is one opinion with "
            f"{len(contributions)} signatures."
            if identical_judges
            else f"{len(set(judge_sets))} distinct judge sets across "
            f"{len(contributions)} parties"
            + (
                f"; {sorted(shared)} is common to all of them, so the "
                f"contributions are correlated to that extent"
                if shared
                else ""
            )
        ),
    }


@dataclass(frozen=True)
class FederatedResult:
    name: str
    point_estimate: float
    ci_low: float
    ci_high: float
    total_n: int
    parties: int
    heterogeneity: float
    diversity: dict[str, Any]
    assumptions: list[str] = field(default_factory=list)
    scope: list[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "point_estimate": self.point_estimate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "total_n": self.total_n,
            "parties": self.parties,
            "heterogeneity": self.heterogeneity,
            "diversity": self.diversity,
            "assumptions": list(self.assumptions),
            "scope": list(self.scope),
            "summary": self.summary,
        }


def aggregate(
    name: str, contributions: Sequence[Contribution], *, assume_independent: bool = True
) -> FederatedResult:
    """Combine party metrics into one figure, with its assumptions attached.

    The point estimate is the n-weighted mean. The interval comes from
    combining per-party variances -- derived from each interval's half-width --
    not from averaging the bounds, which is the error vidimus.metrics refuses
    locally and which is no more correct here.

    Heterogeneity is reported as the spread of party estimates relative to
    their own intervals: a high value means the parties are measuring
    different things and a single pooled figure misrepresents all of them.
    """
    if not contributions:
        raise ValueError("no contributions")
    check_privacy_floor(contributions)

    ests = [c.metric.point_estimate for c in contributions]
    ns = [c.metric.n for c in contributions]
    total_n = sum(ns)
    point = sum(e * n for e, n in zip(ests, ns, strict=True)) / total_n

    # Per-party variance from the reported half-width. Assumes the interval is
    # roughly symmetric and normal-shaped; for a bootstrap interval that is an
    # approximation, and it is listed in the assumptions.
    variances = []
    for c in contributions:
        half = (c.metric.ci_high - c.metric.ci_low) / 2
        variances.append(max((half / 1.96) ** 2, 1e-12))

    weights = [n / total_n for n in ns]
    if assume_independent:
        combined_var = sum(w * w * v for w, v in zip(weights, variances, strict=True))
    else:
        # Worst case under arbitrary correlation: the standard deviations add.
        combined_var = (sum(w * math.sqrt(v) for w, v in zip(weights, variances, strict=True))) ** 2

    half = 1.96 * math.sqrt(combined_var)
    independent_half = 1.96 * math.sqrt(
        sum(w * w * v for w, v in zip(weights, variances, strict=True))
    )
    worst_half = 1.96 * sum(w * math.sqrt(v) for w, v in zip(weights, variances, strict=True))

    # Heterogeneity: spread of estimates against mean within-party sd.
    between = statistics.pstdev(ests) if len(ests) > 1 else 0.0
    within = statistics.fmean(math.sqrt(v) for v in variances)
    het = round(between / within, 3) if within > 0 else 0.0

    div = diversity(contributions)
    assumptions = [
        "each party's interval is approximately symmetric and normal-shaped; "
        "for a bootstrap interval that is an approximation",
        "each party measured what it says it measured -- unverifiable from here",
    ]
    if assume_independent:
        assumptions.append(
            f"the parties are INDEPENDENT. If they are not, this interval is "
            f"too narrow: under arbitrary correlation the half-width would be "
            f"{worst_half:.4f} instead of {independent_half:.4f}, a factor of "
            f"{worst_half / max(independent_half, 1e-12):.1f}"
        )
    else:
        assumptions.append(
            "no independence assumed: the half-width is the worst case under "
            "arbitrary correlation, which is conservative"
        )

    notes = []
    if het > 2.0:
        notes.append(
            f"heterogeneity {het} -- the parties' estimates are spread far "
            f"wider than their own intervals, so they are measuring different "
            f"things and one pooled figure misrepresents all of them"
        )
    if not div["independent_enough_to_corroborate"]:
        notes.append("the parties are not independent enough for agreement to corroborate anything")

    return FederatedResult(
        name=name,
        point_estimate=round(point, 6),
        ci_low=round(max(0.0, point - half), 6),
        ci_high=round(min(1.0, point + half), 6),
        total_n=total_n,
        parties=len({c.party for c in contributions}),
        heterogeneity=het,
        diversity=div,
        assumptions=assumptions,
        scope=[
            "the aggregate is signed over the contributions' digests, so a "
            "verifier can confirm WHICH figures were combined",
            "it cannot confirm that any party measured honestly, or that the "
            "parties' deployments are comparable",
            "agreement between correlated parties is not corroboration",
        ],
        summary=(
            f"{name}: {point:.4f} [{max(0.0, point - half):.4f}, "
            f"{min(1.0, point + half):.4f}] over {total_n:,} items from "
            f"{len({c.party for c in contributions})} parties"
            + ("; " + "; ".join(notes) if notes else "")
        ),
    )
