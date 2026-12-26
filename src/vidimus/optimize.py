"""A8 -- allocating a finite audit budget.

Judging an item costs money and time. The question this module answers is how
many items to judge, and from which strata, to get an interval narrow enough
to decide on -- and, just as often, to show that no affordable sample will.

THE RESULT THIS RESTS ON. For stratified sampling with strata of size N_h and
within-stratum standard deviation S_h, the allocation that minimises the
variance of the overall estimate for a fixed total n is

    n_h  proportional to  N_h * S_h                      (Neyman, 1934)

Proportional allocation (n_h proportional to N_h alone) is the special case
where every stratum has the same spread. When they do not -- and conformance
families rarely do -- Neyman is strictly better, sometimes by a lot. Both are
offered, and `compare_allocations` reports the variance of each so the choice
is visible rather than asserted.

WHAT THIS MODULE REFUSES.

1. ALLOCATING FROM UNKNOWN SPREAD. Neyman needs S_h. Supplying a guess and
   presenting the result as optimal is worse than proportional allocation,
   because it carries false precision. `neyman_allocation` requires measured
   or pilot variances and says which it used.

2. PROMISING A WIDTH IT CANNOT DELIVER. `plan_for_width` returns the required
   n, and when that exceeds the population it says the width is unreachable
   by sampling at all rather than returning the population size and letting
   the caller assume success.

3. OPTIMISING THE WRONG THING. A narrow interval around a metric nobody acts
   on is wasted budget. `value_of_information` compares the interval's width
   to the decision threshold and reports when more sampling cannot change the
   decision -- the cheapest audit is the one not run.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "Allocation",
    "Stratum",
    "compare_allocations",
    "neyman_allocation",
    "plan_for_width",
    "proportional_allocation",
    "value_of_information",
]


@dataclass(frozen=True)
class Stratum:
    """One group in the population, with what is known about its spread.

    `sd` is the within-stratum standard deviation. `sd_source` records where
    it came from, because an allocation computed from a guess is not an
    optimal allocation and the receipt must not imply it was.
    """

    name: str
    size: int
    sd: float | None = None
    sd_source: str = "unknown"

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError(f"stratum {self.name!r} has size {self.size}")
        if self.sd is not None and self.sd < 0:
            raise ValueError(f"stratum {self.name!r} has negative sd {self.sd}")


@dataclass(frozen=True)
class Allocation:
    method: str
    per_stratum: dict[str, int]
    total: int
    expected_variance: float
    expected_width: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "per_stratum": dict(self.per_stratum),
            "total": self.total,
            "expected_variance": self.expected_variance,
            "expected_width": self.expected_width,
            "notes": list(self.notes),
        }


def _largest_remainder(
    weights: Mapping[str, float], total: int, caps: Mapping[str, int]
) -> dict[str, int]:
    """Apportion `total` by weight, exactly, without exceeding each cap.

    Rounding each share independently does not sum to the total; the largest
    remainder method does, which matters when a receipt states a sample size.
    """
    pos = {k: w for k, w in weights.items() if w > 0}
    if not pos:
        raise ValueError("all allocation weights are zero")
    s = sum(pos.values())
    raw = {k: total * w / s for k, w in pos.items()}
    out = {k: min(math.floor(v), caps[k]) for k, v in raw.items()}
    for k in weights:
        out.setdefault(k, 0)
    remaining = total - sum(out.values())
    order = sorted(pos, key=lambda k: raw[k] - math.floor(raw[k]), reverse=True)
    i = 0
    while remaining > 0 and i < len(order) * 4:
        k = order[i % len(order)]
        if out[k] < caps[k]:
            out[k] += 1
            remaining -= 1
        i += 1
    return out


def _variance(strata: Sequence[Stratum], alloc: Mapping[str, int]) -> float:
    """Variance of the stratified mean under this allocation.

    sum_h (W_h^2 * S_h^2 / n_h) with the finite-population correction, where
    W_h is the stratum's population share. Strata with n_h = 0 contribute an
    infinite variance: an allocation that samples none of a stratum cannot
    estimate the overall mean at all, and reporting a finite number for it
    would hide that.
    """
    total_pop = sum(s.size for s in strata)
    var = 0.0
    for s in strata:
        n_h = alloc.get(s.name, 0)
        sd = s.sd if s.sd is not None else 0.5  # worst case for a rate
        w = s.size / total_pop
        if n_h <= 0:
            return math.inf
        fpc = max(0.0, (s.size - n_h) / max(1, s.size - 1))
        var += (w**2) * (sd**2) / n_h * fpc
    return var


def proportional_allocation(strata: Sequence[Stratum], total: int) -> Allocation:
    """n_h proportional to N_h. Optimal only when every stratum has the same
    spread; it is the honest default when the spreads are unknown."""
    if total <= 0:
        raise ValueError("total must be positive")
    caps = {s.name: s.size for s in strata}
    alloc = _largest_remainder({s.name: float(s.size) for s in strata}, total, caps)
    var = _variance(strata, alloc)
    notes = ["proportional to stratum size; optimal only under equal spread"]
    empty = [k for k, v in alloc.items() if v == 0]
    if empty:
        notes.append(
            f"strata receiving no sample: {empty} -- the overall "
            f"estimate is undefined until each stratum has at least "
            f"one item"
        )
    return Allocation(
        "proportional",
        alloc,
        sum(alloc.values()),
        var,
        2 * 1.96 * math.sqrt(var) if math.isfinite(var) else math.inf,
        notes,
    )


def neyman_allocation(strata: Sequence[Stratum], total: int) -> Allocation:
    """n_h proportional to N_h * S_h. Requires measured spreads.

    A guessed S_h presented as optimal is worse than proportional allocation:
    it is no more accurate and it carries false precision into the receipt.
    """
    if total <= 0:
        raise ValueError("total must be positive")
    missing = [s.name for s in strata if s.sd is None]
    if missing:
        raise ValueError(
            f"Neyman allocation needs a within-stratum standard deviation for "
            f"every stratum; missing for {missing}. Measure them on a pilot "
            f"sample, or use proportional_allocation -- a guessed spread does "
            f"not produce an optimal allocation, only a confident-looking one."
        )
    guessed = [s.name for s in strata if s.sd_source == "unknown"]
    caps = {s.name: s.size for s in strata}
    alloc = _largest_remainder({s.name: s.size * (s.sd or 0.0) for s in strata}, total, caps)
    var = _variance(strata, alloc)
    notes = [
        f"Neyman: n_h proportional to N_h*S_h; spreads from {sorted({s.sd_source for s in strata})}"
    ]
    if guessed:
        notes.append(
            f"spreads for {guessed} are marked source 'unknown'; the "
            f"allocation is only as good as those figures"
        )
    empty = [k for k, v in alloc.items() if v == 0]
    if empty:
        notes.append(
            f"strata receiving no sample: {empty} -- a stratum with "
            f"zero measured spread still needs at least one item for "
            f"the overall estimate to be defined"
        )
    return Allocation(
        "neyman",
        alloc,
        sum(alloc.values()),
        var,
        2 * 1.96 * math.sqrt(var) if math.isfinite(var) else math.inf,
        notes,
    )


def compare_allocations(strata: Sequence[Stratum], total: int) -> dict[str, Any]:
    """Both allocations side by side, with the variance each achieves."""
    prop = proportional_allocation(strata, total)
    try:
        ney = neyman_allocation(strata, total)
    except ValueError as e:
        return {
            "proportional": prop.to_dict(),
            "neyman": None,
            "neyman_unavailable": str(e),
            "recommended": "proportional",
            "summary": (
                "Neyman is unavailable without measured spreads; "
                "proportional allocation is the honest default."
            ),
        }
    better = "neyman" if ney.expected_variance < prop.expected_variance else "proportional"
    if math.isfinite(prop.expected_variance) and prop.expected_variance > 0:
        gain = 1 - ney.expected_variance / prop.expected_variance
    else:
        gain = 0.0
    return {
        "proportional": prop.to_dict(),
        "neyman": ney.to_dict(),
        "recommended": better,
        "variance_reduction": round(gain, 4),
        "summary": (
            f"Neyman reduces the variance by {gain:.1%} at the same total sample size ({total}). "
            if gain > 0
            else f"Neyman offers no gain here ({gain:.1%}), which means the strata "
            f"have similar spread; proportional allocation is simpler and "
            f"equally good. "
        )
        + "Both figures assume the supplied spreads are right.",
    }


def plan_for_width(
    population: int, target_width: float, *, p: float = 0.5, confidence: float = 0.95
) -> dict[str, Any]:
    """Sample size for a target interval width, or a statement that there
    isn't one.

    Returns `achievable: False` when the required n exceeds the population,
    instead of returning the population size and letting a caller assume the
    width was met.
    """
    if population <= 0:
        raise ValueError("population must be positive")
    if not 0 < target_width <= 1:
        raise ValueError(f"target_width must be in (0, 1], got {target_width}")
    z = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}.get(confidence)
    if z is None:
        raise ValueError("confidence must be 0.90, 0.95 or 0.99")

    var = max(p * (1 - p), 1e-6)
    n0 = 4 * z * z * var / (target_width**2)
    n = math.ceil(n0 / (1 + (n0 - 1) / population))  # finite population

    if n >= population:
        return {
            "achievable": False,
            "required_n": math.ceil(n0),
            "population": population,
            "target_width": target_width,
            "note": (
                f"a {target_width:.3f}-wide interval at p={p} needs about "
                f"{math.ceil(n0)} items, more than the whole population "
                f"of {population}. Sampling cannot reach this width; "
                f"either audit every item, accept a wider interval, or "
                f"stratify to reduce the spread."
            ),
        }
    return {
        "achievable": True,
        "required_n": n,
        "population": population,
        "target_width": target_width,
        "fraction": round(n / population, 4),
        "note": (
            f"about {n} of {population} items ({n / population:.1%}) for a "
            f"{target_width:.3f}-wide {confidence:.0%} interval at p={p}. "
            f"Normal approximation: poor near 0 and 1, and it ignores the "
            f"bootstrap's own variability."
        ),
    }


def value_of_information(
    current_width: float,
    threshold_distance: float,
    *,
    cost_per_item: float = 0.0,
    current_n: int = 0,
) -> dict[str, Any]:
    """Can more sampling change the decision?

    threshold_distance is how far the point estimate sits from the threshold
    the decision turns on. When the interval is already narrow relative to
    that distance, more items cannot flip the answer and the budget is better
    left unspent -- the cheapest audit is the one not run.
    """
    if current_width < 0 or threshold_distance < 0:
        raise ValueError("width and distance must be non-negative")
    half = current_width / 2
    if threshold_distance > half:
        quadruple = current_n * 4 if current_n else None
        return {
            "more_sampling_can_change_the_decision": False,
            "margin": round(threshold_distance - half, 4),
            "note": (
                f"the estimate sits {threshold_distance:.4f} from the "
                f"threshold and the interval reaches {half:.4f}; the whole "
                f"interval lies on one side, so no additional sampling "
                f"changes the decision. Halving the width would cost about "
                f"{quadruple} items"
                if quadruple
                else "the interval already lies entirely on one side of the threshold"
            )
            + ". Spend the budget elsewhere.",
        }
    needed = (current_width / max(threshold_distance, 1e-9)) ** 2
    extra = max(0, math.ceil(current_n * (needed - 1))) if current_n else None
    return {
        "more_sampling_can_change_the_decision": True,
        "shortfall": round(half - threshold_distance, 4),
        "approximate_items_needed": extra,
        "estimated_cost": (round(extra * cost_per_item, 2) if extra and cost_per_item else None),
        "note": (
            f"the interval spans the threshold by "
            f"{half - threshold_distance:.4f}, so the decision is not yet "
            f"supported. Narrowing an interval is quadratic: a decision "
            f"this close needs roughly {needed:.1f}x the current sample"
            + (f" (about {extra} more items)" if extra else "")
            + "."
        ),
    }
