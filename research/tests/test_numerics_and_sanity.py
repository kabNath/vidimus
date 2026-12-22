"""Equivalence decided in float64, and the B4 sanity gate.

The two defects these cover both produced numbers that looked like results:

  - a fixed 1e-5 tolerance refused an equivalence that was rounding, and
    raising it would have passed a real divergence just as readily;
  - a scorer that could not recognise a correct answer reported 0/200, which
    was read as the model failing.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from research.adapt.data import Example
from research.adapt.numerics import (FLOAT64_GATE, compare_implementations,
                                     rounding_envelope, sweep_backends)
from research.adapt.sanity import (check_can_overfit, check_parameters_move,
                                   check_scorer_can_score,
                                   check_scorer_rejects_wrong_answers,
                                   normalise_answer, run_all, score_answer)


class Tiny(nn.Module):
    def __init__(self, vocab=32, d=16, scale=1.0):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.lin = nn.Linear(d, vocab, bias=False)
        self.scale = scale

    def logits(self, x):
        return self.lin(torch.tanh(self.emb(x))) * self.scale


# ---------------------------------------------------------------------------
# Equivalence
# ---------------------------------------------------------------------------
def test_identical_models_are_equivalent():
    a = Tiny()
    b = Tiny()
    b.load_state_dict(a.state_dict())
    r = compare_implementations(a, b, vocab=32, context=8)
    assert r.equivalent
    assert r.float64_max_rel_diff <= FLOAT64_GATE
    assert r.argmax_agreement == 1.0


def test_a_real_divergence_is_caught_in_float64():
    """A scaled output is a different function, however small the scale.

    float32 might hide it under a loose tolerance; float64 cannot, because
    rounding shrinks with precision and a divergence does not.
    """
    a = Tiny()
    b = Tiny(scale=1.0 + 1e-6)
    b.load_state_dict(a.state_dict(), strict=False)
    r = compare_implementations(a, b, vocab=32, context=8)
    assert not r.equivalent
    assert r.verdict == "ARCHITECTURES DIFFER"
    assert "float64" in r.detail


def test_a_divergence_too_small_for_a_1e5_tolerance_is_still_caught():
    """The failure mode of a fixed threshold, demonstrated.

    This difference is below 1e-5 in float32, so the old check would have
    passed it. In float64 it is far above the gate.
    """
    a = Tiny()
    b = Tiny(scale=1.0 + 1e-7)
    b.load_state_dict(a.state_dict(), strict=False)
    f32_gap = None
    with torch.no_grad():
        x = torch.randint(0, 32, (2, 8))
        f32_gap = float((a.logits(x) - b.logits(x)).abs().max())
    assert f32_gap < 1e-5, f"precondition: the gap must be under the old "\
                           f"tolerance, got {f32_gap:.3e}"
    r = compare_implementations(a, b, vocab=32, context=8)
    assert not r.equivalent, (
        f"a {f32_gap:.3e} float32 gap passed the old 1e-5 tolerance and is a "
        f"real divergence; float64 must catch it")


def test_models_on_different_devices_are_refused():
    a, b = Tiny(), Tiny().to("meta")
    with pytest.raises(ValueError, match="on"):
        compare_implementations(a, b, vocab=32, context=8)


def test_report_records_the_float32_characterisation():
    a = Tiny()
    b = Tiny()
    b.load_state_dict(a.state_dict())
    r = compare_implementations(a, b, vocab=32, context=8)
    assert r.per_length and all("rounding_envelope" in p for p in r.per_length)
    assert r.nll_difference is not None


def test_rounding_envelope_grows_with_length_and_magnitude():
    assert rounding_envelope(1024, 1.0) > rounding_envelope(64, 1.0)
    assert rounding_envelope(64, 10.0) > rounding_envelope(64, 1.0)


def test_sweep_keeps_every_configuration_including_failures():
    def build():
        a = Tiny()
        b = Tiny()
        b.load_state_dict(a.state_dict())
        return a, b
    out = sweep_backends(build, vocab=32, context=8)
    assert "default" in out["configurations"]
    assert out["cuda_available"] == torch.cuda.is_available()
    # Entries may be results or errors; both must be present, never dropped.
    for name, res in out["configurations"].items():
        assert "error" in res or "verdict" in res, name


# ---------------------------------------------------------------------------
# The scorer
# ---------------------------------------------------------------------------
def _examples():
    return [
        Example("requirement_detection", "Text: X\nQuestion: yes or no?",
                "yes", "exact_match"),
        Example("modality_classification", "Text: X\nQuestion: level?",
                "mandatory", "exact_match"),
        Example("legitimate_refusal", "Text: X\nQuestion: latency?",
                "not specified in the provided text", "exact_match"),
        Example("structured_extraction", "Text: X\nReturn JSON",
                '{"normative":true,"modality":"mandatory"}', "json_equal"),
    ]


def test_oracle_scores_one_even_with_a_trailing_decode():
    """The check whose absence let a broken scorer look like a weak model."""
    c = check_scorer_can_score(_examples())
    assert c.passed, c.detail
    assert c.measured["with_continuation"] == c.measured["n"]


def test_the_old_comparison_would_have_scored_zero():
    """Documents the defect: the raw verifier rejects a correct answer that
    is followed by anything, which a decoder without an EOS token always
    produces."""
    from research.adapt.data import verify_answer
    ex = _examples()
    old = sum(verify_answer(e, e.target + "\nThe next sentence is") for e in ex)
    new = sum(score_answer(e, e.target + "\nThe next sentence is") for e in ex)
    assert old == 0, "precondition: the raw verifier rejects continuations"
    assert new == len(ex)


def test_scorer_still_rejects_wrong_answers():
    c = check_scorer_rejects_wrong_answers(_examples())
    assert c.passed, c.detail


def test_normalisation_keeps_multi_word_targets_whole():
    """Truncating to the first word would turn a wrong answer into a match."""
    assert normalise_answer("not specified in the provided text\nText:") == \
        "not specified in the provided text"
    assert not score_answer(_examples()[2], "not\nspecified")


def test_json_answers_are_extracted_from_a_running_decode():
    ex = _examples()[3]
    assert score_answer(ex, '{"normative":true,"modality":"mandatory"} and then')
    assert not score_answer(ex, '{"normative":false,"modality":"mandatory"}')


def test_run_all_blocks_when_a_check_fails():
    from research.adapt.sanity import Check
    out = run_all([Check("a", True, "fine"), Check("b", False, "broken")])
    assert not out["passed"] and out["failed"] == ["b"]
    assert "artefact of the harness" in out["verdict"]


# ---------------------------------------------------------------------------
# Training sanity
# ---------------------------------------------------------------------------
def test_parameters_move_detects_a_dead_step():
    m = Tiny()
    c = check_parameters_move(m, lambda: None)
    assert not c.passed and "Nothing moved" in c.detail


def test_parameters_move_passes_on_a_real_step():
    m = Tiny()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)

    def step():
        x = torch.randint(0, 32, (2, 8))
        m.logits(x).square().mean().backward()
        opt.step()
        opt.zero_grad()
    c = check_parameters_move(m, step)
    assert c.passed, c.detail


def test_parameters_move_detects_a_leaking_freeze():
    """A frozen tensor that changes means the adapter is not isolating."""
    m = Tiny()
    for p in m.emb.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)   # wrongly includes emb

    def step():
        x = torch.randint(0, 32, (2, 8))
        m.logits(x).square().mean().backward()
        for p in m.emb.parameters():                   # simulate the leak
            p.data.add_(0.01)
        opt.step()
        opt.zero_grad()
    c = check_parameters_move(m, step)
    assert not c.passed
    assert "FROZEN" in c.detail


def test_can_overfit_detects_a_loop_that_does_not_train():
    flat = check_can_overfit(lambda i: 2.0, steps=10)
    assert not flat.passed
    falling = check_can_overfit(lambda i: 2.0 * (0.9 ** i), steps=30)
    assert falling.passed


# ---------------------------------------------------------------------------
# The train/score contract: one prompt format, one terminator
# ---------------------------------------------------------------------------
def test_training_and_scoring_use_the_same_prompt_format():
    """Training appended "\\nAnswer: " and scoring did not, so the model was
    asked to continue a string it had never been trained on. One constant,
    read by both, is what keeps them in step."""
    import inspect
    from research.adapt import pipeline as pl
    train_src = inspect.getsource(pl._sft_train)
    score_src = inspect.getsource(pl.greedy_answer)
    assert "ANSWER_PREFIX" in train_src, "training must use the shared prefix"
    assert "answer_prefix" in score_src, "scoring must use the shared prefix"
    assert pl.ANSWER_PREFIX and pl.ANSWER_SUFFIX


def test_the_terminator_is_both_supervised_and_used_as_a_stop():
    """A stop string the model was never taught is never produced, and a
    terminator taught but not used as a stop is never acted on. A memorised
    "no" came out as "nopopesaalyesa" with only one half in place."""
    import inspect
    from research.adapt import pipeline as pl
    assert "ANSWER_SUFFIX" in inspect.getsource(pl._sft_train), \
        "the terminator must be part of the supervised target"
    assert "stop" in inspect.getsource(pl.greedy_answer), \
        "decoding must stop at the terminator"


def test_stratified_sample_preserves_family_proportions():
    from research.adapt.data import stratified_sample
    pop = ([Example("a", f"p{i}", "x", "exact_match") for i in range(60)]
           + [Example("b", f"q{i}", "y", "exact_match") for i in range(30)]
           + [Example("c", f"r{i}", "z", "exact_match") for i in range(10)])
    out, st = stratified_sample(pop, 20, seed=0)
    assert len(out) == 20
    assert st["sampled"] == {"a": 12, "b": 6, "c": 2}
    assert set(st["sampled"]) == set(st["population"]), (
        "a family present in the population must not vanish from the sample; "
        "the first-24 slice contained zero legitimate_refusal items")


def test_a_naive_slice_can_miss_a_family_entirely():
    """What stratification fixes, shown rather than asserted."""
    pop = ([Example("a", f"p{i}", "x", "exact_match") for i in range(60)]
           + [Example("c", f"r{i}", "z", "exact_match") for i in range(10)])
    assert {e.task for e in pop[:20]} == {"a"}, "the slice misses family c"
    from research.adapt.data import stratified_sample
    out, _ = stratified_sample(pop, 20, seed=0)
    assert {e.task for e in out} == {"a", "c"}
