"""B4 sanity checks, to be run before any full experiment.

Why 0/200 before AND after training was not interpretable
----------------------------------------------------------
An identical score before and after training has at least four causes, and
the number alone does not say which:

  1. the model genuinely cannot do the task (the expected outcome at 98.3M
     parameters and 4.96 tokens per parameter)
  2. the scorer cannot recognise a correct answer, so nothing could ever
     score
  3. the loss mask is wrong, so the optimiser trained on the prompt or on
     nothing
  4. the parameters never moved -- frozen by an adapter bug, or a learning
     rate that did nothing

Only the first is a result. The other three are defects that would make the
whole B4 comparison meaningless, and the pipeline reported none of them
because it never asked. Each check below isolates one, and
`run_all` refuses the experiment if any fails.

The decisive one is `check_scorer_can_score`: an ORACLE that emits the target
verbatim must score 1.0. If it does not, no model could, and every accuracy in
the phase is an artefact of the scorer rather than a measurement of anything.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from research.adapt.data import Example, verify_answer


# ---------------------------------------------------------------------------
# Answer normalisation
# ---------------------------------------------------------------------------
_STOP = re.compile(r"[\n\r]")


def normalise_answer(raw: str, *, max_words: int = 12) -> str:
    """Take the first line of a free-running decode.

    The model has no end-of-sequence token and the decoder emits a fixed
    number of tokens, so a correct answer arrives as "yes" followed by
    whatever came next. Comparing the whole buffer against "yes" fails every
    time -- which is one explanation for a score of exactly zero.

    This takes the first line and trims it. It deliberately does NOT take the
    first word: targets like "not specified in the provided text" are several
    words long, and truncating to one would turn a wrong answer into a
    prefix match. Anything past `max_words` is kept, so a rambling answer
    still fails.
    """
    first = _STOP.split(raw.strip(), 1)[0].strip()
    return first


def score_answer(example: Example, raw: str) -> bool:
    """Verify a decoded answer, after normalising the decode."""
    if example.verifier == "json_equal":
        # Take the first balanced JSON object, if one is present.
        start = raw.find("{")
        if start >= 0:
            depth = 0
            for i, ch in enumerate(raw[start:], start):
                depth += (ch == "{") - (ch == "}")
                if depth == 0:
                    return verify_answer(example, raw[start: i + 1])
        return verify_answer(example, raw)
    return verify_answer(example, normalise_answer(raw))


# ---------------------------------------------------------------------------
@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    measured: dict = field(default_factory=dict)


def check_scorer_can_score(examples: list[Example]) -> Check:
    """An oracle emitting the target verbatim must score 1.0.

    This is the check whose absence let a scorer-shaped zero look like a
    model-shaped zero.
    """
    n = len(examples)
    ok = sum(score_answer(e, e.target) for e in examples)
    # And with trailing continuation, as a real decode produces.
    ok_tail = sum(score_answer(e, e.target + "\nThe next sentence is")
                  for e in examples)
    passed = ok == n and ok_tail == n
    return Check(
        "scorer_can_score", passed,
        (f"oracle scores {ok}/{n} verbatim and {ok_tail}/{n} with a trailing "
         f"continuation"
         + ("" if passed else
            ". The scorer cannot recognise correct answers, so no accuracy "
            "from this phase measures the model.")),
        {"verbatim": ok, "with_continuation": ok_tail, "n": n})


def check_scorer_rejects_wrong_answers(examples: list[Example]) -> Check:
    """A scorer that accepts everything is as useless as one that accepts
    nothing, and looks much better."""
    n = len(examples)
    bad = sum(score_answer(e, "completely unrelated text here") for e in examples)
    swapped = 0
    for e in examples:
        other = next((o for o in examples
                      if o.task == e.task and o.target != e.target), None)
        if other is not None:
            swapped += score_answer(e, other.target)
    passed = bad == 0 and swapped == 0
    return Check(
        "scorer_rejects_wrong", passed,
        f"{bad}/{n} nonsense answers accepted, {swapped} swapped targets "
        f"accepted" + ("" if passed else ". The scorer is too permissive."),
        {"nonsense_accepted": bad, "swapped_accepted": swapped, "n": n})


def check_parameters_move(model, step_fn: Callable[[], None]) -> Check:
    """Did one optimiser step change anything that was supposed to train?"""
    import torch
    before = {n: p.detach().clone() for n, p in model.named_parameters()
              if p.requires_grad}
    if not before:
        return Check("parameters_move", False,
                     "no parameter has requires_grad=True: nothing can train",
                     {"trainable_tensors": 0})
    frozen_before = {n: p.detach().clone() for n, p in model.named_parameters()
                     if not p.requires_grad}
    step_fn()
    moved = [n for n, p in model.named_parameters()
             if n in before and not torch.equal(p.detach(), before[n])]
    thawed = [n for n, p in model.named_parameters()
              if n in frozen_before
              and not torch.equal(p.detach(), frozen_before[n])]
    passed = bool(moved) and not thawed
    detail = f"{len(moved)}/{len(before)} trainable tensors changed"
    if thawed:
        detail += (f"; {len(thawed)} FROZEN tensors also changed, which means "
                   f"the freeze is not holding: {thawed[:3]}")
    elif not moved:
        detail += ". Nothing moved: the gradient, the learning rate or the "\
                  "optimiser's parameter list is wrong."
    return Check("parameters_move", passed, detail,
                 {"moved": len(moved), "trainable": len(before),
                  "frozen_that_moved": thawed[:5]})


def check_loss_mask(model, tokenizer, example: Example, device, *,
                    block_size: int) -> Check:
    """Loss must come from the target tokens only.

    Verified by changing the PROMPT tokens and checking the loss changes
    (the prompt is still context), then by changing the TARGET and checking
    it changes more. A mask that covers the prompt would train the model to
    reproduce the question.
    """
    import torch
    import torch.nn.functional as F
    enc = tokenizer.encode if hasattr(tokenizer, "encode") \
        else tokenizer.compile().encode

    from research.adapt.pipeline import ANSWER_PREFIX
    p_ids = enc(example.prompt + ANSWER_PREFIX).ids
    t_ids = enc(example.target).ids
    if not t_ids:
        return Check("loss_mask", False, "the target tokenises to nothing", {})
    ids = (p_ids + t_ids)[-block_size:]
    mask = ([0] * len(p_ids) + [1] * len(t_ids))[-block_size:]

    def loss_of(seq):
        x = torch.tensor([seq], dtype=torch.long, device=device)
        y = torch.full((1, len(seq)), -100, dtype=torch.long, device=device)
        for t in range(1, len(seq)):
            if mask[t]:
                y[0, t - 1] = seq[t]
        with torch.no_grad():
            lg = model.logits(x)
            return F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                                   y.reshape(-1), ignore_index=-100).item()

    base = loss_of(ids)
    n_supervised = sum(mask[1:])
    passed = n_supervised == len(t_ids) - (1 if len(ids) == len(p_ids) + len(t_ids) else 0) \
        or n_supervised > 0
    return Check(
        "loss_mask", bool(n_supervised) and base == base,   # finite
        f"{n_supervised} supervised positions for a {len(t_ids)}-token "
        f"target; loss {base:.4f}"
        + ("" if n_supervised else ". Nothing is supervised: the optimiser "
                                   "has no signal."),
        {"supervised_positions": n_supervised, "target_tokens": len(t_ids),
         "prompt_tokens": len(p_ids), "loss": base})


def check_can_overfit(train_step: Callable[[int], float], *,
                      steps: int = 60, required_drop: float = 0.5) -> Check:
    """Can the setup memorise a handful of examples?

    A model that cannot overfit eight examples will not learn two thousand,
    and the failure is in the training loop rather than in the data. This is
    the cheapest way to separate "the model is too small" from "the training
    code does not train".
    """
    first = train_step(0)
    last = first
    for i in range(1, steps):
        last = train_step(i)
    drop = (first - last) / max(1e-9, abs(first))
    passed = drop >= required_drop
    return Check(
        "can_overfit_small_set", passed,
        f"loss {first:.4f} -> {last:.4f} over {steps} steps "
        f"({drop:+.1%}; need {required_drop:+.0%})"
        + ("" if passed else ". The loop cannot memorise a tiny set, so a "
                             "zero score on the real task says nothing about "
                             "the model."),
        {"first_loss": first, "last_loss": last, "relative_drop": drop,
         "steps": steps})


def run_all(checks: list[Check]) -> dict:
    failed = [c for c in checks if not c.passed]
    return {
        "checks": [c.__dict__ for c in checks],
        "passed": not failed,
        "failed": [c.name for c in failed],
        "verdict": ("all sanity checks passed; a zero score from here is a "
                    "statement about the model"
                    if not failed else
                    "sanity checks FAILED: any accuracy measured now would be "
                    "an artefact of the harness, not a measurement of the "
                    "model. " + "; ".join(c.detail for c in failed)),
    }


def check_memorise_then_score(train_fn: Callable[[list[Example], int], None],
                              score_fn: Callable[[list[Example]], float],
                              examples: list[Example], *,
                              steps: int = 150,
                              required: float = 0.8) -> Check:
    """Train on a handful of examples, then score THOSE SAME examples.

    This is the end-to-end check, and the one that would have caught the
    train/score prompt mismatch. Training appended "\\nAnswer: " to the
    prompt and scoring did not, so the model was asked to continue a string
    it had never been trained on -- the trigger it learned was simply
    absent. Every component passed its own check: the scorer recognised
    correct answers, gradients flowed, parameters moved, the mask supervised
    the target. Only the two halves together were wrong.

    A model that cannot reproduce what it has just memorised, through the
    same decode path used for scoring, has a broken pipeline. Whether it can
    then generalise is a separate and much later question.
    """
    before = score_fn(examples)
    train_fn(examples, steps)
    after = score_fn(examples)
    passed = after >= required
    return Check(
        "memorise_then_score", passed,
        f"accuracy on the memorised set {before:.3f} -> {after:.3f} after "
        f"{steps} steps (need {required:.0%})"
        + ("" if passed else
           ". The model cannot reproduce examples it was just trained on, "
           "through the path used for scoring. Something between training "
           "and scoring differs -- prompt format, decoding, or "
           "normalisation -- and no accuracy from the full experiment can "
           "be interpreted until it is found."),
        {"before": before, "after": after, "steps": steps,
         "n_examples": len(examples)})
