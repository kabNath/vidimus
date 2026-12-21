"""The configs' analytic parameter count, against the model actually built.

`research/configs/pretrain.py` derives token budgets and GPU-hour projections
from an analytic parameter count. The benchmark builds a real model and counts
its tensors. Two formulas for the same quantity drift: a bias term added to the
model, or a LayerNorm made bias-free, changes the real count while the formula
goes on returning the old one, and every budget downstream is then quietly
wrong in a way no other test sees.

The 124M row is the one that matters, because the measured throughput is
attached to it: if the formula and the model disagree about what "124M" is,
the measured tokens/s and the projected hours belong to different models.

The tolerance here is a drift alarm, not an accuracy claim. 0.5% is loose
enough to survive harmless bookkeeping differences and tight enough to catch a
whole bias vector or an embedding counted twice.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from research.configs.pretrain import CONFIGS, MEASURED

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


@pytest.mark.parametrize("name", ["30m", "57m", "124m", "355m"])
def test_analytic_count_matches_the_built_model(bench, name):
    cfg = CONFIGS[name]
    # The benchmark's Preset uses GPT-2's field names and defaults its
    # vocabulary to 50304 (padded for tensor-core alignment). The config is
    # built at ITS OWN vocabulary so the two counts describe the same model;
    # padding is a separate choice, checked below.
    preset = bench.Preset(
        n_layer=cfg.layers, n_head=cfg.heads, n_embd=cfg.d_model,
        block_size=cfg.context, vocab_size=cfg.vocab_size)
    model = bench.TinyGPT(preset)
    built = sum(p.numel() for p in model.parameters())
    analytic = cfg.params
    rel = abs(built - analytic) / built
    assert rel < 0.005, (
        f"{name}: analytic {analytic:,} vs built {built:,} "
        f"({rel*100:.3f}% apart). One of the two formulas has drifted; the "
        f"token budget and GPU-hour projection for this row are derived from "
        f"the analytic one.")


def test_the_measured_row_agrees_with_what_was_measured(bench):
    """The anchor's count must match the figure reported from the GPU."""
    cfg = CONFIGS["124m"]
    rel = abs(cfg.params - MEASURED["params"]) / MEASURED["params"]
    assert rel < 0.005, (
        f"the 124M config counts {cfg.params:,} parameters but the measurement "
        f"was reported for {MEASURED['params']:,} ({rel*100:.3f}% apart). The "
        f"measured throughput and the projected hours would then describe "
        f"different models.")


def test_flop_model_reproduces_the_measured_tflops():
    """FLOP/token x measured tokens/s must give the reported TFLOP/s.

    This is the end-to-end check on the FLOP model. It caught the missing tied
    head once already: without that term the implied figure is 12.7% low.
    """
    cfg = CONFIGS["124m"]
    implied = cfg.tokens_per_second * cfg.flops_per_token / 1e12
    rel = abs(implied - MEASURED["achieved_tflops"]) / MEASURED["achieved_tflops"]
    assert rel < 0.01, (
        f"implied {implied:.2f} TFLOP/s vs reported "
        f"{MEASURED['achieved_tflops']} ({rel*100:.2f}% apart)")


def test_dropping_the_tied_head_would_fail_this_check():
    """The check above must be capable of failing."""
    cfg = CONFIGS["124m"]
    naive = 6 * cfg.params                      # the model before the fix
    implied = cfg.tokens_per_second * naive / 1e12
    rel = abs(implied - MEASURED["achieved_tflops"]) / MEASURED["achieved_tflops"]
    assert rel > 0.05, (
        "the naive 6N model is within 5% of the reported figure, so the "
        "previous test would not have caught its omission")


def test_measured_row_is_the_only_one_claiming_measurement():
    measured = [k for k, c in CONFIGS.items()
                if c.measured_tokens_per_second is not None]
    assert measured == ["124m"], (
        f"{measured} claim measured throughput; only 124m has been measured on "
        f"hardware. Extrapolated rows must not carry a measured figure.")
    for k, c in CONFIGS.items():
        if k != "124m":
            assert c.summary()["mfu_is_tautological"] is True
            assert "extrapolat" in " ".join(c.notes).lower() or \
                   c.throughput_source == "extrapolated"


def test_vram_headroom_is_recorded_for_the_anchor():
    """The anchor fits at 21.46 of 24 GiB. Deterministic kernels may need more
    workspace, so the remaining slack is part of the configuration record."""
    slack = MEASURED["vram_gib"] - MEASURED["peak_vram_reserved_gib"]
    assert 0 < slack < 4, f"unexpected slack {slack:.2f} GiB"


def test_vocabulary_padding_difference_is_known(bench):
    """The benchmark pads the vocabulary to 50304; the configs state 50257.

    Padding to a multiple of 64 helps tensor-core alignment and is a reasonable
    default, but it is a different model: 47 extra rows of the embedding, tied
    to the head. This test pins the size of that difference so it is a recorded
    choice rather than an unexplained discrepancy between two files.
    """
    cfg = CONFIGS["124m"]
    built = {}
    for v in (cfg.vocab_size, 50304):
        p = bench.Preset(n_layer=cfg.layers, n_head=cfg.heads,
                         n_embd=cfg.d_model, block_size=cfg.context,
                         vocab_size=v)
        built[v] = sum(t.numel() for t in bench.TinyGPT(p).parameters())
    delta = built[50304] - built[cfg.vocab_size]
    # Tied embedding: one row per added token, counted once.
    assert delta == (50304 - cfg.vocab_size) * cfg.d_model, (
        f"padding added {delta:,} parameters, expected "
        f"{(50304 - cfg.vocab_size) * cfg.d_model:,} -- the head may no longer "
        f"be tied to the embedding")
    assert delta / built[cfg.vocab_size] < 0.001, "padding cost above 0.1%"
