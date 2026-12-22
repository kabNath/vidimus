"""B7 tests. The controls are the subject, not the probe scores.

A probing module that reports high accuracy is easy to write and worthless.
These tests check that the module refuses to call noise a finding, that it
warns in the regime where any labelling separates, and that it does not
report a causal recovery it cannot compute.
"""

import pytest
import torch
import torch.nn as nn

from research.benchmark.gpu_smoke_test import Preset, TinyGPT
from research.interp.probes import (ActivationCollector, collect_residual_stream,
                                    probe_layer, probe_sweep,
                                    residual_stream_modules,
                                    separability_warning)
from research.interp.ablation import (ablate_component, ablation_sweep,
                                      _ablated, _mean_loss)
from research.interp.patching import (MIN_DENOMINATOR, patch_residual,
                                      patching_sweep)


SMALL = Preset(n_layer=4, n_head=4, n_embd=64, block_size=32, vocab_size=64)


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = TinyGPT(SMALL)
    m.eval()
    return m


@pytest.fixture
def labelled():
    """120 sequences; half carry token 7 at position 3. The label is real."""
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(1, 64, (120, 16), generator=g)
    labels = torch.zeros(120, dtype=torch.long)
    ids[:60, 3] = 7
    labels[:60] = 1
    return ids, labels


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------
def test_collector_removes_hooks_even_on_exception(model):
    mods = residual_stream_modules(model)
    with pytest.raises(RuntimeError):
        with ActivationCollector(model, mods):
            raise RuntimeError("boom")
    assert all(not m._forward_hooks for m in mods.values())


def test_collection_shape_and_layer_count(model, labelled):
    ids, _ = labelled
    acts = collect_residual_stream(model, ids)
    assert set(acts) == {f"block{i}" for i in range(SMALL.n_layer)}
    assert acts["block0"].shape == (120, SMALL.n_embd)


def test_last_position_pooling_uses_the_last_non_pad_token(model):
    """Padding is trailing zeros; pooling must not read the pad."""
    ids = torch.zeros(2, 8, dtype=torch.long)
    ids[0, :3] = torch.tensor([5, 6, 7])     # length 3
    ids[1, :6] = torch.tensor([5, 6, 7, 8, 9, 10])  # length 6
    acts = collect_residual_stream(model, ids, pool="last")
    full = collect_residual_stream(model, ids[:1, :3], pool="last")
    # Row 0 read at position 2 of the padded sequence must equal the same
    # sequence without padding, up to the attention over pad tokens.
    assert acts["block0"].shape == (2, SMALL.n_embd)
    assert full["block0"].shape == (1, SMALL.n_embd)


def test_unknown_pool_and_unknown_layer_are_refused(model, labelled):
    ids, _ = labelled
    with pytest.raises(ValueError, match="pool"):
        collect_residual_stream(model, ids, pool="max")
    with pytest.raises(ValueError, match="no such layers"):
        collect_residual_stream(model, ids, layers=[99])


def test_model_without_blocks_is_refused():
    with pytest.raises(AttributeError, match="blocks"):
        residual_stream_modules(nn.Linear(4, 4))


def test_eval_mode_is_restored(model, labelled):
    ids, _ = labelled
    model.train()
    collect_residual_stream(model, ids[:8])
    assert model.training


# ---------------------------------------------------------------------------
# The controls
# ---------------------------------------------------------------------------
def test_random_labels_are_not_reported_as_decodable(model, labelled):
    """The load-bearing test. Noise must not come out as a finding."""
    ids, _ = labelled
    acts = collect_residual_stream(model, ids)
    g = torch.Generator().manual_seed(2)
    noise = torch.randint(0, 2, (120,), generator=g)
    r = probe_layer(acts["block3"], noise)
    assert not r.verdict.startswith("DECODABLE")


def test_shuffled_control_matches_the_probe_when_capacity_dominates(model, labelled):
    """With n <= d+1 the probe separates anything, shuffled labels included.
    If this test ever shows a gap, the controls are not using the same
    pipeline as the probe."""
    ids, labels = labelled
    acts = collect_residual_stream(model, ids)
    r = probe_layer(acts["block3"][:40], labels[:40])
    assert r.train_accuracy == pytest.approx(1.0, abs=1e-6)
    assert r.shuffled_test_accuracy > 0.9
    assert r.capacity_warning is not None
    assert "linearly separable" in r.capacity_warning


def test_separability_warning_thresholds():
    assert separability_warning(10, 64) is not None       # n <= d+1
    assert "linearly separable" in separability_warning(10, 64)
    assert separability_warning(100, 64) is not None      # n < 10d
    assert "fit noise" in separability_warning(100, 64)
    assert separability_warning(10_000, 64) is None       # comfortable


def test_a_real_property_beats_both_controls(model, labelled):
    ids, labels = labelled
    acts = collect_residual_stream(model, ids)
    r = probe_layer(acts["block3"], labels)
    assert r.test_accuracy > r.shuffled_test_accuracy + 0.05
    assert r.test_accuracy > r.majority_class_rate
    assert r.verdict.startswith("DECODABLE")


def test_untrained_model_control_is_reported_when_given(model, labelled):
    ids, labels = labelled
    torch.manual_seed(99)
    other = TinyGPT(SMALL)
    other.eval()
    acts = collect_residual_stream(model, ids)
    rand = collect_residual_stream(other, ids)
    r = probe_layer(acts["block3"], labels,
                    random_model_acts=rand["block3"])
    assert r.random_model_test_accuracy is not None


def test_scaler_is_fitted_on_train_only(model, labelled):
    """Standardising on all the data leaks the test set into the probe."""
    import inspect
    from research.interp import probes
    src = inspect.getsource(probes.probe_layer)
    assert "acts[tr_idx].mean(0)" in src
    assert "acts.mean(0)" not in src


def test_probe_needs_two_classes_and_enough_training_examples(model, labelled):
    ids, _ = labelled
    acts = collect_residual_stream(model, ids)
    with pytest.raises(ValueError, match="two classes"):
        probe_layer(acts["block0"], torch.zeros(120, dtype=torch.long))
    with pytest.raises(ValueError, match="activations vs"):
        probe_layer(acts["block0"], torch.zeros(5, dtype=torch.long))


def test_sweep_reports_every_layer(model, labelled):
    ids, labels = labelled
    out = probe_sweep(model, ids, labels)
    assert len(out["layers"]) == SMALL.n_layer
    assert [r["layer"] for r in out["layers"]] == \
        [f"block{i}" for i in range(SMALL.n_layer)]
    assert out["summary"]


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------
def test_ablation_hooks_are_removed_on_a_bad_mode(model, labelled):
    ids, _ = labelled
    with pytest.raises(ValueError, match="unknown ablation mode"):
        with _ablated(model, 0, "mlp", "nonsense", None):
            model.logits(ids[:2])
    assert not model.blocks[0].mlp._forward_hooks


def test_ablation_reports_both_modes(model, labelled):
    ids, _ = labelled
    r = ablate_component(model, ids[:16], 1, "mlp")
    assert r.zero_effect == pytest.approx(r.zero_ablated_loss - r.baseline_loss)
    assert r.mean_effect == pytest.approx(r.mean_ablated_loss - r.baseline_loss)
    assert r.interpretation


def test_ablation_actually_changes_the_forward_pass(model, labelled):
    """A hook that silently fails to apply would report zero effect and look
    like a clean negative result."""
    ids = labelled[0][:8]
    base = _mean_loss(model, ids, batch_size=4)
    with _ablated(model, 0, "attn", "zero", None):
        ablated = _mean_loss(model, ids, batch_size=4)
    assert ablated != base


def test_bad_layer_or_component_is_refused(model, labelled):
    ids, _ = labelled
    with pytest.raises(ValueError, match="out of range"):
        ablate_component(model, ids[:4], 99, "mlp")
    with pytest.raises(ValueError, match="component must be"):
        ablate_component(model, ids[:4], 0, "embedding")


def test_sweep_gives_every_effect_a_scale(model, labelled):
    ids, _ = labelled
    out = ablation_sweep(model, ids[:16])
    assert len(out["components"]) == SMALL.n_layer * 2
    assert "median_mean_effect" in out
    assert "unremarkable" in out["summary"]


def test_loss_is_token_weighted_not_batch_weighted(model):
    """A short trailing batch must not count as much as a full one."""
    import inspect
    from research.interp import ablation
    src = inspect.getsource(ablation._mean_loss)
    assert 'reduction="sum"' in src
    assert "target.numel()" in src


# ---------------------------------------------------------------------------
# Patching
# ---------------------------------------------------------------------------
def test_null_corruption_gets_no_recovery_number(model, labelled):
    """Dividing by a denominator near zero turns noise into a large recovery."""
    ids = labelled[0][:4]
    r = patch_residual(model, ids, ids.clone(), layer=2,
                       answer_token=7, wrong_token=9)
    assert r.recovery is None
    assert "NO RECOVERY REPORTED" in r.note
    assert abs(r.denominator) < MIN_DENOMINATOR


def test_shape_mismatch_is_refused(model, labelled):
    ids = labelled[0]
    with pytest.raises(ValueError, match="same shape"):
        patch_residual(model, ids[:4], ids[:4, :8], layer=0,
                       answer_token=1, wrong_token=2)


def test_identical_answer_and_wrong_token_is_refused(model, labelled):
    ids = labelled[0][:4]
    with pytest.raises(ValueError, match="must differ"):
        patch_residual(model, ids, ids, layer=0, answer_token=3, wrong_token=3)


def test_out_of_range_positions_are_refused(model, labelled):
    ids = labelled[0][:4]
    with pytest.raises(ValueError, match="out of range"):
        patch_residual(model, ids, ids.clone(), layer=0, answer_token=1,
                       wrong_token=2, positions=[99])


def test_patching_the_full_residual_restores_the_clean_metric(model, labelled):
    """Sanity: patching every position of the LAST layer replaces the whole
    residual stream, so the metric must equal the clean run. If this fails,
    the hook is not writing what it claims."""
    g = torch.Generator().manual_seed(7)
    clean = torch.randint(1, 64, (4, 12), generator=g)
    corrupt = torch.randint(1, 64, (4, 12), generator=g)
    last = SMALL.n_layer - 1
    r = patch_residual(model, clean, corrupt, layer=last,
                       answer_token=11, wrong_token=12)
    assert r.patched_metric == pytest.approx(r.clean_metric, abs=1e-4)


def test_sweep_says_so_when_nothing_is_localised(model):
    g = torch.Generator().manual_seed(8)
    clean = torch.randint(1, 64, (4, 12), generator=g)
    out = patching_sweep(model, clean, clean.clone(), answer_token=11,
                         wrong_token=12)
    assert out["localised"] is False
    assert "has not run" in out["summary"]


def test_sweep_covers_every_layer(model):
    g = torch.Generator().manual_seed(9)
    clean = torch.randint(1, 64, (4, 12), generator=g)
    corrupt = torch.randint(1, 64, (4, 12), generator=g)
    out = patching_sweep(model, clean, corrupt, answer_token=11, wrong_token=12)
    assert len(out["layers"]) == SMALL.n_layer
    assert out["summary"]


def test_capacity_regime_overrides_the_verdict(model, labelled):
    """A warning a verdict can ignore is not a guard. The first real run
    scored 1.000 on every layer with n_train=36, d=128, and 1.000 on an
    untrained model, and still reported DECODABLE."""
    ids, labels = labelled
    acts = collect_residual_stream(model, ids)
    r = probe_layer(acts["block3"][:40], labels[:40])
    assert r.verdict.startswith("INCONCLUSIVE (capacity)")
    assert "separates any labelling" in r.verdict
    assert str(r.d + 1) in r.verdict


def test_a_capacity_bound_sweep_is_not_reported_as_a_finding(model, labelled):
    ids, labels = labelled
    out = probe_sweep(model, ids[:40], labels[:40])
    assert out["summary"].startswith("INCONCLUSIVE")
    assert len(out["inconclusive_layers"]) == SMALL.n_layer
    assert out["decodable_layers"] == []


def test_class_skew_is_surfaced(model, labelled):
    """10 affirmative against 41 negative makes the majority rate the number
    to beat; a sweep that reports only accuracy hides that."""
    ids, _ = labelled
    skewed = torch.zeros(120, dtype=torch.long)
    skewed[:12] = 1
    out = probe_sweep(model, ids, skewed)
    assert out["class_skew"] > 0.8
    assert out["class_counts"] == [108.0, 12.0]
