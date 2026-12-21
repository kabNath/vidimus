"""The configs, against the model actually built and the figures measured.

Three things drift silently and this file stops each of them:

1. Two formulas for one quantity. The configs derive token budgets and hours
   analytically; the benchmark builds a real model and counts tensors. A bias
   term added to one side leaves every downstream budget quietly wrong.

2. A config whose geometry is not the geometry that ran. This happened: the
   57M row carried 8 layers while the benchmark ran 10, understating the rung
   by 10.5% of its parameters, and nothing caught it until the measurements
   came back. `test_configs_match_the_benchmark_presets` is that catch.

3. A measured figure that does not reconcile with its own throughput. All
   three rungs now agree with the FLOP model to within 0.1%, which is what
   makes the three runs credible as a set; if an edit broke that, the configs
   would be quoting numbers that no longer describe each other.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from research.configs.pretrain import (HOST, LADDER_AS_MEASURED,
                                       LADDER_CONTROLLED, PEAK_TFLOPS, RUNGS,
                                       ladder_summary)

torch = pytest.importorskip("torch", reason="benchmark model needs torch")

BENCH = Path(__file__).resolve().parents[1] / "benchmark" / "gpu_smoke_test.py"


@pytest.fixture(scope="module")
def bench():
    if not BENCH.exists():
        pytest.skip(f"{BENCH} not present")
    spec = importlib.util.spec_from_file_location("gpu_smoke_test", BENCH)
    mod = importlib.util.module_from_spec(spec)
    # Register before executing: @dataclass resolves its own module out of
    # sys.modules while processing the class, and a module loaded by spec alone
    # is not there yet, so decoration raises on a None module.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build(bench, cfg):
    preset = bench.Preset(n_layer=cfg.layers, n_head=cfg.heads,
                          n_embd=cfg.d_model, block_size=cfg.context,
                          vocab_size=cfg.vocab_size)
    return sum(t.numel() for t in bench.TinyGPT(preset).parameters())


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", RUNGS)
def test_configs_match_the_benchmark_presets(bench, name):
    """The as-measured configs must BE the presets that ran.

    A config that merely resembles the preset attaches measured throughput to
    a model that was never measured.
    """
    cfg = LADDER_AS_MEASURED[name]
    preset = bench.PRESETS[name]
    assert (cfg.layers, cfg.heads, cfg.d_model, cfg.context, cfg.vocab_size) == \
           (preset.n_layer, preset.n_head, preset.n_embd, preset.block_size,
            preset.vocab_size), (
        f"{name}: config is L={cfg.layers} H={cfg.heads} d={cfg.d_model} "
        f"ctx={cfg.context} V={cfg.vocab_size}, the benchmark ran "
        f"L={preset.n_layer} H={preset.n_head} d={preset.n_embd} "
        f"ctx={preset.block_size} V={preset.vocab_size}. The measured "
        f"throughput on this row would describe a different model.")


@pytest.mark.parametrize("name", RUNGS)
def test_analytic_count_matches_the_built_model(bench, name):
    cfg = LADDER_AS_MEASURED[name]
    built = _build(bench, cfg)
    rel = abs(built - cfg.params) / built
    assert rel < 0.005, (
        f"{name}: analytic {cfg.params:,} vs built {built:,} "
        f"({rel*100:.3f}% apart)")


# ---------------------------------------------------------------------------
# Measurements reconcile
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,reported_mfu", [
    ("30m", 0.302), ("57m", 0.390), ("124m", 0.457)])
def test_measured_mfu_reconciles_with_throughput(name, reported_mfu):
    """FLOP/token x measured tokens/s / peak must give the reported MFU."""
    cfg = LADDER_AS_MEASURED[name]
    implied = (cfg.measured_tokens_per_second * cfg.flops_per_token
               / (PEAK_TFLOPS * 1e12))
    assert abs(implied - reported_mfu) / reported_mfu < 0.01, (
        f"{name}: implied MFU {implied*100:.2f}% vs reported "
        f"{reported_mfu*100:.1f}%")
    assert cfg.measured_mfu == reported_mfu


def test_mfu_rises_with_scale():
    """Measured 30.2 / 39.0 / 45.7. Monotone, and the reason extrapolating
    from the anchor was 41% optimistic at the smallest rung."""
    mfus = [LADDER_AS_MEASURED[k].measured_mfu for k in RUNGS]
    assert mfus == sorted(mfus), f"MFU not monotone in size: {mfus}"
    assert mfus[0] < mfus[-1] * 0.75, (
        "the smallest rung is within 75% of the largest rung's MFU; the "
        "warning in the configs about extrapolation would no longer hold")


def test_dropping_the_tied_head_would_fail_the_reconciliation():
    """The reconciliation above must be capable of failing."""
    cfg = LADDER_AS_MEASURED["124m"]
    naive = 6 * cfg.params                      # the model before the fix
    implied = cfg.measured_tokens_per_second * naive / (PEAK_TFLOPS * 1e12)
    assert abs(implied - cfg.measured_mfu) / cfg.measured_mfu > 0.05, (
        "the naive 6N model is within 5% of the reported MFU, so the "
        "reconciliation would not have caught its omission")


# ---------------------------------------------------------------------------
# The as-measured ladder is not a controlled experiment, and says so
# ---------------------------------------------------------------------------
def test_as_measured_ladder_declares_its_mixed_context():
    s = ladder_summary(LADDER_AS_MEASURED, "as-measured")
    assert s["contexts"] == [512, 1024]
    assert s["context_held_constant"] is False
    assert any("CONTEXT IS NOT CONSTANT" in c for c in s["caveats"]), (
        "a ladder with mixed context must say so in its own caveats; a reader "
        "taking these rows as a scaling comparison would confound scale with "
        "context")
    assert s["rungs_measured"] == "3/3"
    assert s["total_gpu_hours_compute_only"] == pytest.approx(10.34, abs=0.05)


def test_controlled_ladder_holds_context_and_refuses_a_fake_total():
    s = ladder_summary(LADDER_CONTROLLED, "controlled")
    assert s["contexts"] == [1024]
    assert s["context_held_constant"] is True
    assert s["rungs_measured"] == "1/3"
    assert s["total_gpu_hours_compute_only"] is None, (
        "a total over rungs with no measured throughput would read as a budget")
    assert "why_no_total" in s


@pytest.mark.parametrize("name", ["30m", "57m"])
def test_controlled_rungs_carry_no_measured_figures(name):
    """Re-contexted rungs must not inherit the 512-context measurements."""
    cfg = LADDER_CONTROLLED[name]
    assert cfg.context == 1024
    assert cfg.measured_tokens_per_second is None
    assert cfg.measured_mfu is None
    assert cfg.gpu_hours is None
    assert any("UNMEASURED" in n for n in cfg.notes)


def test_no_extrapolation_path_remains():
    """A row without a measurement reports nothing, never a derived guess.

    The previous version scaled throughput by FLOP cost from the anchor and was
    41% optimistic. The machinery is gone; this fails if it comes back.
    """
    cfg = LADDER_CONTROLLED["30m"]
    assert cfg.gpu_hours is None
    assert cfg.summary()["tokens_per_second"] is None
    assert cfg.summary()["measured"] is False


# ---------------------------------------------------------------------------
# VRAM
# ---------------------------------------------------------------------------
def test_vram_headroom_is_recorded_per_rung():
    cap = HOST["vram_gib"]
    slack = {k: cap - LADDER_AS_MEASURED[k].measured_vram_reserved_gib
             for k in RUNGS}
    assert slack["124m"] < 3, (
        f"the anchor had 2.54 GiB free; got {slack['124m']:.2f}")
    assert slack["30m"] > 10 and slack["57m"] > 10, (
        "rungs 1-2 had >10 GiB free, which is what makes re-running them at "
        "context 1024 plausible")
    assert all(v > 0 for v in slack.values())


def test_vocabulary_padding_difference_is_known(bench):
    """50304 is 50257 padded to a multiple of 64 for tensor-core alignment:
    47 extra tied rows, pinned here as a recorded choice."""
    cfg = LADDER_AS_MEASURED["124m"]
    assert cfg.vocab_size == 50304
    padded = _build(bench, cfg)
    bare = _build(bench, replace(cfg, vocab_size=50257))
    assert padded - bare == (50304 - 50257) * cfg.d_model, (
        "padding cost is not one tied row per added token; the head may no "
        "longer be tied to the embedding")
    assert (padded - bare) / bare < 0.001
