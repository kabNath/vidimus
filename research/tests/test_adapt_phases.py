import pytest


# ---------------------------------------------------------------------------
# Which labels set the baseline's rule
# ---------------------------------------------------------------------------
def _ex(task, target):
    from research.adapt.data import Example
    return Example(task=task, prompt="p", target=target, verifier="exact_match")


def test_baseline_fitted_on_eval_labels_is_labelled_an_oracle():
    """majority_baseline(scored_val) read the modal target from the very items
    the models are scored on, which made the 79.5% figure a competitor that
    had been shown the evaluation labels."""
    from research.adapt.phases import majority_baseline
    ev = [_ex("t1", "yes")] * 6 + [_ex("t1", "no")] * 4
    out = majority_baseline(ev)
    assert "ORACLE" in out["_overall"]["fitted_on"]
    assert out["_overall"]["accuracy"] == 0.6


def test_honest_baseline_fits_on_train_and_measures_on_eval():
    from research.adapt.phases import baseline_pair
    train = [_ex("t1", "no")] * 8 + [_ex("t1", "yes")] * 2
    ev = [_ex("t1", "yes")] * 6 + [_ex("t1", "no")] * 4
    bp = baseline_pair(ev, train)
    # train says "no", which is right on only 4 of the 10 eval items
    assert bp["honest_fitted_on_train"]["_overall"]["accuracy"] == 0.4
    assert bp["oracle_on_eval_labels"]["_overall"]["accuracy"] == 0.6
    assert bp["hindsight_gap"] == pytest.approx(0.2)
    assert bp["use_for_gating"] == "honest_fitted_on_train"


def test_a_family_absent_from_train_gets_no_invented_rule():
    from research.adapt.phases import baseline_pair
    train = [_ex("t1", "no")] * 4
    ev = [_ex("t1", "no")] * 4 + [_ex("t2", "yes")] * 4
    bp = baseline_pair(ev, train)
    honest = bp["honest_fitted_on_train"]
    assert honest["_overall"]["tasks_without_a_rule"] == ["t2"]
    assert honest["t2"]["majority_target"] is None


def test_overall_count_is_exact_not_rounded_then_truncated():
    """The previous version summed accuracies rounded to 4 places and called
    int() on the total, flooring any non-integral product."""
    from research.adapt.phases import majority_baseline
    ev = [_ex("t1", "yes")] * 7 + [_ex("t1", "no")] * 6 + [_ex("t2", "no")] * 9
    out = majority_baseline(ev)
    assert out["_overall"]["correct"] == 7 + 9
    assert out["t1"]["correct"] == 7 and out["t2"]["correct"] == 9


# ---------------------------------------------------------------------------
# Paired comparison
# ---------------------------------------------------------------------------
def test_mcnemar_needs_the_same_items_in_the_same_order():
    from research.adapt.phases import mcnemar
    with pytest.raises(ValueError, match="same items"):
        mcnemar([True, False], [True])
    with pytest.raises(ValueError, match="no items"):
        mcnemar([], [])


def test_mcnemar_on_identical_predictions_tests_nothing():
    from research.adapt.phases import mcnemar
    a = [True, False, True, True]
    r = mcnemar(a, list(a))
    assert r["discordant"] == 0 and r["p_value"] == 1.0
    assert "agree on every item" in r["note"]


def test_mcnemar_is_sensitive_where_marginal_intervals_are_not():
    """The point of the paired test: the same margins that overlap on
    marginal intervals can be clearly separated once the errors are paired."""
    from research.adapt.phases import mcnemar, wilson
    n = 200
    a = [True] * 92 + [False] * 108          # 0.460
    b = [True] * 73 + [False] * 127          # 0.365
    la, ha = wilson(92, n)
    lb, hb = wilson(73, n)
    assert not (la > hb or lb > ha), "marginal intervals should overlap here"
    assert mcnemar(a, b)["p_value"] < 0.05   # paired separates them


def test_holm_keeps_fifteen_tests_from_manufacturing_a_winner():
    """Fifteen pairwise tests at alpha=0.05 expect about one false positive."""
    import random
    from research.adapt.phases import paired_comparison
    rng = random.Random(0)
    # Six arms drawn from the SAME distribution: nothing should survive.
    preds = {f"arm{i}": [rng.random() < 0.4 for _ in range(200)]
             for i in range(6)}
    out = paired_comparison(preds)
    assert out["n_tests"] == 15
    assert out["significant_after_holm"] == []
    assert "not a result" in out["summary"]


def test_paired_comparison_refuses_mismatched_item_counts():
    from research.adapt.phases import paired_comparison
    with pytest.raises(ValueError, match="different item counts"):
        paired_comparison({"a": [True] * 10, "b": [True] * 9})


def test_score_model_records_per_item_outcomes_in_order():
    """A paired test cannot recover item order from per-task aggregates."""
    from research.adapt.phases import score_model
    ev = [_ex("t1", "yes"), _ex("t2", "no"), _ex("t1", "yes")]
    out = score_model(lambda e: e.target, ev)
    assert out["_per_item"] == [True, True, True]
    assert len(out["_per_item"]) == len(ev)


# ---------------------------------------------------------------------------
# Rebaselining a finished run without touching its receipt
# ---------------------------------------------------------------------------
def test_rebaseline_is_not_a_pipeline_stage():
    """It is a correction applied to a finished run, never a step of one:
    putting it in ORDER would make `all` silently rewrite baselines."""
    from research.adapt.pipeline import ORDER
    assert "rebaseline" not in ORDER


def test_rebaseline_refuses_a_different_sample_size(tmp_path, monkeypatch):
    """A baseline measured on another sample is not a correction of this one."""
    import json
    from research.adapt import pipeline as P

    out = tmp_path / "run"
    out.mkdir()
    (out / "b4.json").write_text(json.dumps({
        "metrics": {"majority_baseline": {"_overall": {"n": 200}}, "arms": {}}}))
    for name in ("tasks_train.jsonl", "tasks_val.jsonl"):
        (out / name).write_text("".join(
            json.dumps({"task": "t1", "prompt": "p", "target": "no",
                        "verifier": "exact_match"}) + "\n" for _ in range(40)))

    run_dir = str(out)

    class Args:
        out = run_dir
        score_items = 10          # deliberately not 200
        seed = 0

    calls = []
    monkeypatch.setattr(P, "die",
                        lambda msg, code=1: calls.append(msg) or (_ for _ in ()).throw(SystemExit(code)))
    with pytest.raises(SystemExit):
        P.cmd_rebaseline(Args())
    assert any("is not a correction of this one" in c for c in calls)


def test_rebaseline_states_what_it_does_not_attest():
    """No model is loaded and nothing is re-scored, so no arm's accuracy can
    have changed -- a receipt that did not say so would invite the opposite
    reading."""
    import inspect
    from research.adapt import pipeline as P
    src = inspect.getsource(P.cmd_rebaseline)
    assert "no model was \"\n                            \"loaded" in src or \
           "no model was" in src
    assert "original b4.json was read and not modified" in src
    assert '"unmodified": True' in src


def test_rebaseline_verifies_the_original_digest_after_writing():
    """Reading a receipt and claiming it is unmodified is not the same as
    checking."""
    import inspect
    from research.adapt import pipeline as P
    src = inspect.getsource(P.cmd_rebaseline)
    assert src.count("orig_digest") >= 3
    assert "changed during rebaselining" in src
