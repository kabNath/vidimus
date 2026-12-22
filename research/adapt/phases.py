"""B3, B4, B5 as gated phases.

The gate that matters most
--------------------------
A 98.3M-parameter model trained at 4.96 tokens per parameter on Wikipedia is
very unlikely to follow instructions. Instruction following is not a small
effect at this scale; models that do it are one to two orders of magnitude
larger and fully trained. So B4 is run, honestly, and its gate asks the
question that decides whether B5 means anything: **does the fine-tuned model
beat the trivial baseline of always answering the majority class?**

If it does not, DPO and RLVR cannot be interpreted. DPO optimises a preference
between two sampled answers; if both are noise, the preference is noise.
RLVR's reward is a verifier; if the model almost never satisfies it, the
gradient is almost always zero and what little signal exists is dominated by
whichever degenerate string happens to score. Running them anyway would burn
GPU hours and produce numbers that look like results.

So the gate blocks, keeps everything measured, and says why. That is the
requested behaviour -- "conserver les résultats et bloquer les étapes
dépendantes" -- applied to the phase most likely to need it.

Baselines every phase is measured against
------------------------------------------
- **majority class**: always answer the most frequent target. A fine-tuned
  model below this has learned nothing usable.
- **base model, no adaptation**: the pretrained checkpoint, measured on the
  same test items with the same decoder.
- **SFT without B3**: the isolation arm. Without it, any B4 gain could be
  B3's and nobody could tell.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable

from research.adapt.data import Example


# ---------------------------------------------------------------------------
@dataclass
class GateResult:
    name: str
    passed: bool
    detail: str
    measured: dict = field(default_factory=dict)
    blocks: list[str] = field(default_factory=list)


@dataclass
class PhaseResult:
    phase: str
    status: str                       # completed | blocked | failed
    gates: list[GateResult] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    cost: dict = field(default_factory=dict)
    artefacts: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["gates"] = [asdict(g) for g in self.gates]
        return d


# ---------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """A proportion from n trials needs an interval, not a point.

    Delegates to vidimus.metrics.wilson_interval. Three copies of this
    calculation existed and two disagreed at n=0; one implementation is the
    fix, and the library is where a consumer can reach it.
    """
    from vidimus.metrics import wilson_interval
    return wilson_interval(k, n, z)


def majority_baseline(examples: list[Example],
                      fit_on: list[Example] | None = None) -> dict:
    """Accuracy of always answering the most frequent target, per task.

    WHICH LABELS SET THE RULE IS THE WHOLE QUESTION. With fit_on=None the
    modal target is read from `examples` themselves -- the same items the
    models are scored on. That baseline has seen the evaluation labels, so it
    is an ORACLE, and comparing a model against it asks the model to beat a
    competitor that was told the answers' distribution. The pipeline did
    exactly this: majority_baseline(scored_val) made the 79.5% figure an
    oracle on the scoring sample.

    Pass fit_on=<training examples> for the honest comparator: the rule comes
    from train, the accuracy is measured on `examples`. Both are reported,
    because the gap between them says how much of the baseline was hindsight.

    The counting itself is exact. The previous version summed per-task
    accuracies ROUNDED to four places and then truncated with int(), which
    silently floored any total whose product was not integral.
    """
    def _per_task(items, rule_items):
        counts = Counter(e.target for e in rule_items)
        top = counts.most_common(1)[0][0]
        k = sum(1 for e in items if e.target == top)
        lo, hi = wilson(k, len(items))
        return top, k, {"n": len(items), "majority_target": top,
                        "correct": k, "accuracy": round(k / len(items), 4),
                        "ci95": [round(lo, 4), round(hi, 4)]}

    by_task_fit: dict[str, list[Example]] = {}
    for e in (fit_on if fit_on is not None else examples):
        by_task_fit.setdefault(e.task, []).append(e)

    out, total_k, unseen = {}, 0, []
    for task in sorted({e.task for e in examples}):
        items = [e for e in examples if e.task == task]
        rule_items = by_task_fit.get(task)
        if not rule_items:
            # A family present at evaluation and absent from the fit set has
            # no rule. Guessing one would invent the comparator.
            unseen.append(task)
            out[task] = {"n": len(items), "majority_target": None,
                         "correct": 0, "accuracy": 0.0, "ci95": [0.0, 0.0],
                         "note": "task absent from the fit set; no rule"}
            continue
        _, k, rec = _per_task(items, rule_items)
        out[task] = rec
        total_k += k

    n = len(examples)
    lo, hi = wilson(total_k, n) if n else (0.0, 0.0)
    out["_overall"] = {
        "n": n, "correct": total_k,
        "accuracy": round(total_k / max(1, n), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "fitted_on": ("the evaluation items themselves (ORACLE: this baseline "
                      "has seen the labels it is scored against)"
                      if fit_on is None else
                      f"a separate fit set of {len(fit_on)} examples"),
        "tasks_without_a_rule": unseen,
    }
    return out


def baseline_pair(eval_examples: list[Example],
                  train_examples: list[Example]) -> dict:
    """Both baselines side by side, with the hindsight gap between them."""
    oracle = majority_baseline(eval_examples)
    honest = majority_baseline(eval_examples, fit_on=train_examples)
    gap = oracle["_overall"]["accuracy"] - honest["_overall"]["accuracy"]
    return {
        "oracle_on_eval_labels": oracle,
        "honest_fitted_on_train": honest,
        "hindsight_gap": round(gap, 4),
        "use_for_gating": "honest_fitted_on_train",
        "note": (f"The oracle baseline scores "
                 f"{oracle['_overall']['accuracy']:.3f} and the honest one "
                 f"{honest['_overall']['accuracy']:.3f}; the "
                 f"{gap:+.3f} difference is hindsight, not model quality. "
                 f"Gating against the oracle asks a model to beat a "
                 f"competitor that was shown the evaluation labels."),
    }


def score_model(answer_fn: Callable[[Example], str],
                examples: list[Example]) -> dict:
    """Run the verifier over a split. Never called on test before a freeze."""
    # score_answer normalises the decode first. The raw verifier compares
    # the whole buffer, so a correct answer followed by the decoder's next
    # tokens failed -- an oracle scored 0/96 that way, which is what the
    # reported 0/200 actually measured.
    from research.adapt.sanity import score_answer
    per_task: dict[str, list[bool]] = {}
    # Per-item outcomes in the ORDER GIVEN. A paired test across methods needs
    # the same items in the same positions; recovering that order afterwards
    # from per-task aggregates is impossible, so it is recorded here or not at
    # all.
    per_item: list[bool] = []
    for ex in examples:
        ok = score_answer(ex, answer_fn(ex))
        per_task.setdefault(ex.task, []).append(ok)
        per_item.append(bool(ok))
    out = {}
    total_ok = total = 0
    for task, results in sorted(per_task.items()):
        k, n = sum(results), len(results)
        lo, hi = wilson(k, n)
        out[task] = {"n": n, "correct": k, "accuracy": round(k / n, 4),
                     "ci95": [round(lo, 4), round(hi, 4)]}
        total_ok += k
        total += n
    lo, hi = wilson(total_ok, total)
    out["_overall"] = {"n": total, "correct": total_ok,
                       "accuracy": round(total_ok / max(1, total), 4),
                       "ci95": [round(lo, 4), round(hi, 4)]}
    out["_per_item"] = per_item
    return out


def beats(a: dict, b: dict) -> dict:
    """Does a beat b with non-overlapping 95% intervals?

    Overlapping intervals are not a tie and not a difference: they mean this
    sample cannot separate them. Reported as such rather than resolved by the
    point estimates.
    """
    ao, bo = a["_overall"], b["_overall"]
    separated = ao["ci95"][0] > bo["ci95"][1]
    worse = ao["ci95"][1] < bo["ci95"][0]
    return {
        "a_accuracy": ao["accuracy"], "a_ci95": ao["ci95"],
        "b_accuracy": bo["accuracy"], "b_ci95": bo["ci95"],
        "a_better": separated, "a_worse": worse,
        "indistinguishable": not separated and not worse,
        "reading": ("a is better: intervals do not overlap" if separated else
                    "a is worse: intervals do not overlap" if worse else
                    "intervals overlap: this sample cannot separate them"),
    }


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------
def gate_b3_no_catastrophic_forgetting(general_before: float,
                                       general_after: float,
                                       *, max_relative_loss: float = 0.05
                                       ) -> GateResult:
    """Continued pretraining must not wreck the general ability it started with."""
    rel = (general_after - general_before) / max(1e-9, general_before)
    ok = rel <= max_relative_loss
    return GateResult(
        name="b3_no_catastrophic_forgetting",
        passed=ok,
        detail=(f"general-domain loss moved {general_before:.4f} -> "
                f"{general_after:.4f} ({rel:+.2%}); budget {max_relative_loss:+.0%}"
                + ("" if ok else ". Continued pretraining degraded the general "
                   "ability more than allowed; the replay mixture is too thin "
                   "or the learning rate too high.")),
        measured={"general_loss_before": general_before,
                  "general_loss_after": general_after,
                  "relative_change": round(rel, 6)},
        blocks=[] if ok else ["b4_with_cpt"])


def gate_b4_beats_majority(model_score: dict, majority: dict) -> GateResult:
    """The question that decides whether B5 can mean anything."""
    cmp = beats(model_score, majority)
    ok = cmp["a_better"]
    detail = (f"fine-tuned {cmp['a_accuracy']:.3f} {cmp['a_ci95']} vs "
              f"majority-class {cmp['b_accuracy']:.3f} {cmp['b_ci95']}: "
              f"{cmp['reading']}")
    if not ok:
        detail += (". DPO and RLVR are blocked. DPO optimises a preference "
                   "between two sampled answers and RLVR rewards a verifier "
                   "the model must sometimes satisfy; neither is "
                   "interpretable from a model at or below the trivial "
                   "baseline. This is the expected outcome for a 98M model "
                   "trained at 4.96 tokens per parameter, and it is a "
                   "result, not a failure of the pipeline.")
    return GateResult(name="b4_beats_majority_baseline", passed=ok,
                      detail=detail, measured=cmp,
                      blocks=[] if ok else ["b5_dpo", "b5_rlvr"])


def gate_b5_reward_is_reachable(verifier_hit_rate: float, *,
                                minimum: float = 0.05) -> GateResult:
    """RLVR needs the reward to fire sometimes, or the gradient is zero."""
    ok = verifier_hit_rate >= minimum
    return GateResult(
        name="b5_reward_reachable", passed=ok,
        detail=(f"the verifier accepts {verifier_hit_rate:.1%} of sampled "
                f"answers; minimum {minimum:.0%}"
                + ("" if ok else ". Below this the reward is almost always "
                   "zero, the policy gradient is dominated by whichever "
                   "degenerate string happens to score, and the run would "
                   "consume GPU hours to produce noise.")),
        measured={"verifier_hit_rate": verifier_hit_rate, "minimum": minimum},
        blocks=[] if ok else ["b5_rlvr"])


def gate_test_untouched(sealed_digest: str, test_examples: list[Example]
                        ) -> GateResult:
    """The test split must be the one that was sealed."""
    import hashlib
    keys = sorted(e.key() for e in test_examples)
    digest = hashlib.sha256("\n".join(keys).encode()).hexdigest()
    ok = digest == sealed_digest
    return GateResult(
        name="test_split_unchanged", passed=ok,
        detail=("the test split matches its seal" if ok else
                "the test split has changed since it was sealed: a score "
                "against it cannot be compared with any earlier one"),
        measured={"sealed": sealed_digest[:16], "now": digest[:16]})


# ---------------------------------------------------------------------------
# Cost accounting
# ---------------------------------------------------------------------------
class CostMeter:
    """Wall time, peak VRAM and tokens, per phase."""

    def __init__(self, device=None):
        self.device = device
        self._t0 = None
        self.tokens = 0

    def __enter__(self):
        import torch
        if self.device is not None and getattr(self.device, "type", "") == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        import torch
        if self.device is not None and getattr(self.device, "type", "") == "cuda":
            torch.cuda.synchronize()
            self.peak_allocated_gb = torch.cuda.max_memory_allocated() / 1e9
            self.peak_reserved_gb = torch.cuda.max_memory_reserved() / 1e9
        else:
            self.peak_allocated_gb = self.peak_reserved_gb = None
        self.seconds = time.perf_counter() - self._t0
        return False

    def report(self) -> dict:
        return {
            "seconds": round(self.seconds, 2),
            "gpu_hours": round(self.seconds / 3600, 5),
            "peak_vram_allocated_gb": (round(self.peak_allocated_gb, 3)
                                       if self.peak_allocated_gb else None),
            "peak_vram_reserved_gb": (round(self.peak_reserved_gb, 3)
                                      if self.peak_reserved_gb else None),
            "tokens": self.tokens,
            "tokens_per_second": (round(self.tokens / self.seconds)
                                  if self.seconds > 0 and self.tokens else None),
            "measured_on": ("cuda" if self.peak_allocated_gb is not None
                            else "cpu -- VRAM figures unavailable"),
        }


class Budget:
    """A wall-clock budget shared across phases, with a clean stop."""

    def __init__(self, max_hours: float, stop_file: Path | None = None):
        self.max_seconds = max_hours * 3600
        self.stop_file = Path(stop_file) if stop_file else None
        self.t0 = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    @property
    def remaining(self) -> float:
        return max(0.0, self.max_seconds - self.elapsed)

    def should_stop(self) -> tuple[bool, str]:
        if self.stop_file and self.stop_file.exists():
            return True, f"STOP file at {self.stop_file}"
        if self.remaining <= 0:
            return True, f"budget of {self.max_seconds/3600:.2f} h exhausted"
        return False, ""

    def report(self) -> dict:
        return {"max_hours": round(self.max_seconds / 3600, 3),
                "elapsed_hours": round(self.elapsed / 3600, 4),
                "remaining_hours": round(self.remaining / 3600, 4)}


# ---------------------------------------------------------------------------
# Paired comparison between methods
# ---------------------------------------------------------------------------
def mcnemar(a_correct: list[bool], b_correct: list[bool]) -> dict:
    """Exact two-sided McNemar on the same items answered by two methods.

    Marginal confidence intervals ignore that every arm answered the SAME
    examples, which throws away most of the available information: at n=200
    none of the fifteen pairs among the six B4 variants separate on marginal
    intervals, while the same margins can be significant or not depending
    entirely on how the errors overlap. Only the per-item predictions decide
    it; aggregate percentages cannot.

    The exact binomial is used rather than the chi-square approximation
    because the discordant count is often small, and the approximation is
    anti-conservative there.
    """
    if len(a_correct) != len(b_correct):
        raise ValueError(f"{len(a_correct)} vs {len(b_correct)} items: a paired "
                         f"test needs the same items in the same order")
    if not a_correct:
        raise ValueError("no items")
    b01 = sum(1 for a, b in zip(a_correct, b_correct) if not a and b)
    b10 = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)
    n_disc = b01 + b10
    if n_disc == 0:
        return {"n": len(a_correct), "a_only": 0, "b_only": 0, "discordant": 0,
                "p_value": 1.0, "significant": False,
                "note": "the two methods agree on every item; nothing to test"}
    # Two-sided exact: 2 * P(X <= min(b01, b10)) under Binomial(n_disc, 0.5)
    tail = sum(math.comb(n_disc, i) for i in range(min(b01, b10) + 1))
    p = min(1.0, 2 * tail / 2 ** n_disc)
    return {
        "n": len(a_correct),
        "a_only": b10, "b_only": b01, "discordant": n_disc,
        "accuracy_a": round(sum(a_correct) / len(a_correct), 4),
        "accuracy_b": round(sum(b_correct) / len(b_correct), 4),
        "p_value": round(p, 6),
        "significant": p < 0.05,
        "note": (f"{b10} items only A got right, {b01} only B; exact two-sided "
                 f"p = {p:.4f}. This is a difference between two methods on "
                 f"these items, not evidence that either is useful."),
    }


def paired_comparison(predictions: dict[str, list[bool]], *,
                      alpha: float = 0.05) -> dict:
    """Every pair of methods, with a correction for the number of tests.

    Fifteen pairwise tests at alpha=0.05 expect about one false positive by
    chance, so an uncorrected sweep of pairs manufactures a winner. Holm is
    applied: it controls the family-wise error rate and is uniformly more
    powerful than Bonferroni.
    """
    names = sorted(predictions)
    lengths = {len(v) for v in predictions.values()}
    if len(lengths) != 1:
        raise ValueError(f"methods scored different item counts {lengths}: a "
                         f"paired test needs the same items for every method")

    tests = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = mcnemar(predictions[a], predictions[b])
            tests.append({"a": a, "b": b, **r})

    # Holm-Bonferroni, largest p first is wrong; sort ascending and compare
    # each to alpha/(m - i).
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p_value"])
    m = len(tests)
    rejected_so_far = True
    for rank, idx in enumerate(order):
        threshold = alpha / (m - rank)
        tests[idx]["holm_threshold"] = round(threshold, 6)
        # Holm stops at the first failure: everything after stays accepted.
        if rejected_so_far and tests[idx]["p_value"] <= threshold:
            tests[idx]["significant_holm"] = True
        else:
            rejected_so_far = False
            tests[idx]["significant_holm"] = False

    survivors = [t for t in tests if t["significant_holm"]]
    accuracies = {n: round(sum(v) / len(v), 4) for n, v in predictions.items()}
    best = max(accuracies, key=accuracies.get)
    return {
        "methods": names,
        "accuracies": accuracies,
        "n_items": len(next(iter(predictions.values()))),
        "tests": tests,
        "n_tests": m,
        "alpha": alpha,
        "significant_after_holm": [f"{t['a']} vs {t['b']}" for t in survivors],
        "best_accuracy": best,
        "summary": (
            f"{len(survivors)}/{m} pairs differ after Holm correction at "
            f"alpha={alpha}. {best} has the highest raw accuracy "
            f"({accuracies[best]:.3f})"
            + ("" if survivors else
               ", but NO pair is separated once the number of comparisons is "
               "accounted for: the ordering of these methods is not a result")
            + ". A difference between methods is not evidence that the better "
              "one clears the task baseline."),
    }
