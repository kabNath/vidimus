"""B8 tests. The measurement discipline is the subject, not the numbers.

An inference benchmark is easy to write and easy to make optimistic. These
tests check that the module synchronises, warms up, reports a distribution,
refuses to invent a memory figure on CPU, and never trades size against an
unmeasured quality.
"""

import math

import pytest
import torch
import torch.nn as nn

from research.benchmark.gpu_smoke_test import Preset, TinyGPT
from research.infer.bench import (benchmark_decode, benchmark_prefill,
                                  measure_memory, sweep, time_calls)
from research.infer.quantize import (VARIANTS, compare_variants, make_variant,
                                     parameter_bytes, perplexity)


TINY = Preset(n_layer=2, n_head=2, n_embd=64, block_size=128, vocab_size=256)
CPU = torch.device("cpu")


@pytest.fixture
def model():
    torch.manual_seed(0)
    return TinyGPT(TINY).eval()


@pytest.fixture
def eval_ids():
    g = torch.Generator().manual_seed(3)
    return torch.randint(0, 256, (12, 48), generator=g)


# ---------------------------------------------------------------------------
# Timing discipline
# ---------------------------------------------------------------------------
def test_timing_reports_a_distribution_not_a_mean():
    t = time_calls(lambda: None, device=CPU, label="noop", repeats=20, warmup=2)
    assert t.n == 20
    assert t.min_ms <= t.p50_ms <= t.p95_ms <= t.p99_ms <= t.max_ms
    assert t.stdev_ms >= 0.0


def test_warmup_samples_are_kept_not_discarded_silently(model):
    """A warm-up no slower than the steady state means it was insufficient --
    worth seeing, not hiding."""
    ids = torch.zeros(1, 32, dtype=torch.long)
    t = time_calls(lambda: model.logits(ids), device=CPU, label="p",
                   repeats=5, warmup=3)
    assert len(t.warmup_ms) == 3
    assert all(w > 0 for w in t.warmup_ms)


def test_timing_synchronises_around_the_clock():
    """On CUDA, timing without synchronize() measures kernel QUEUEING."""
    import inspect
    from research.infer import bench
    src = inspect.getsource(bench.time_calls)
    assert src.count("_sync(device)") >= 4  # both sides, warmup and measured
    assert "torch.cuda.synchronize" in inspect.getsource(bench._sync)


def test_zero_repeats_is_refused():
    with pytest.raises(ValueError, match="repeats"):
        time_calls(lambda: None, device=CPU, label="x", repeats=0)


def test_quantiles_use_nearest_rank_not_interpolation():
    """With 30 samples an interpolated p99 is invented from two observations."""
    t = time_calls(lambda: None, device=CPU, label="n", repeats=10, warmup=0)
    assert t.p99_ms == t.max_ms  # nearest-rank p99 of 10 samples is the max


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
def test_cpu_memory_says_unavailable_rather_than_zero(model):
    """A zero reads like a measurement. It is not one."""
    out = measure_memory(lambda: model.logits(torch.zeros(1, 8, dtype=torch.long)),
                         device=CPU)
    assert out["available"] is False
    assert "CUDA-only" in out["reason"]
    assert "peak_allocated_mb" not in out


# ---------------------------------------------------------------------------
# Prefill and decode kept apart
# ---------------------------------------------------------------------------
def test_prefill_and_decode_are_reported_separately(model):
    pf = benchmark_prefill(model, batch=2, length=32, vocab=256, device=CPU,
                           repeats=4, warmup=1)
    dc = benchmark_decode(model, batch=1, prompt_length=16, new_tokens=4,
                          vocab=256, device=CPU, repeats=2, warmup=1)
    assert pf["phase"] == "prefill" and dc["phase"] == "decode"
    assert "not comparable to decode throughput" in pf["note"]
    assert "no KV cache" in dc["note"]
    assert dc["ms_per_token_p50"] > 0


def test_decode_past_block_size_raises_instead_of_truncating(model):
    """A truncated run would report the cost of generating fewer tokens."""
    with pytest.raises(ValueError, match="exceeds block_size"):
        benchmark_decode(model, batch=1, prompt_length=120, new_tokens=32,
                         vocab=256, device=CPU, repeats=1, warmup=0)


def test_sweep_labels_cpu_figures_as_non_predictive(model):
    out = sweep(model, vocab=256, device=CPU, batches=(1,), lengths=(32,),
                decode_tokens=4, repeats=3)
    assert out["on_gpu"] is False
    assert out["gpu_name"] is None
    assert "must not be presented as deployment numbers" in out["summary"]


def test_sweep_covers_every_shape(model):
    out = sweep(model, vocab=256, device=CPU, batches=(1, 2), lengths=(16, 32),
                decode_tokens=4, repeats=2)
    assert len(out["prefill"]) == 4
    shapes = {(r["batch"], r["length"]) for r in out["prefill"]}
    assert shapes == {(1, 16), (1, 32), (2, 16), (2, 32)}


# ---------------------------------------------------------------------------
# Size accounting
# ---------------------------------------------------------------------------
def test_tied_weights_are_counted_once(model):
    dedup = parameter_bytes(model)
    with_dupes = sum(
        t.numel() * t.element_size()
        for _, t in list(model.named_parameters(remove_duplicate=False))
        + list(model.named_buffers(remove_duplicate=False)))
    assert dedup < with_dupes


# ---------------------------------------------------------------------------
# Quantisation
# ---------------------------------------------------------------------------
def test_the_reference_model_is_never_mutated(model):
    """A quantisation that mutated the reference would make every later
    comparison meaningless."""
    before = model.blocks[0].mlp[0].weight.clone()
    make_variant(model, "nf4", CPU)
    make_variant(model, "fp16", CPU)
    assert torch.equal(model.blocks[0].mlp[0].weight, before)
    assert model.blocks[0].mlp[0].weight.dtype == torch.float32


def test_nf4_leaves_the_tied_head_in_fp32(model):
    """A 4-bit claim is false if the head that produces the logits is not."""
    q, info = make_variant(model, "nf4", CPU)
    assert q.tok.weight.dtype == torch.float32
    assert info["linear_layers_quantised"] > 0
    assert "tied" in info["excluded"]


def test_nf4_converts_attention_and_verifies_equivalence_first(model):
    """MultiheadAttention reads out_proj.weight directly in its forward, so a
    module without .weight raises mid-forward. The conversion that fixes it
    must be proven value-preserving before anything is quantised, or the
    quality numbers measure the conversion."""
    q, info = make_variant(model, "nf4", CPU)
    assert "attention_converted" in info
    assert info["attention_converted"]["modules"] == TINY.n_layer
    # and the result must actually run
    out = q.logits(torch.zeros(1, 8, dtype=torch.long))
    assert out.shape == (1, 8, TINY.vocab_size)
    assert torch.isfinite(out).all()


def test_unknown_variant_is_refused(model):
    with pytest.raises(ValueError, match="variant must be"):
        make_variant(model, "int3", CPU)


def test_perplexity_is_computed_in_float32(model, eval_ids):
    """Summing fp16 losses loses low-order bits and flatters a degraded model."""
    import inspect
    from research.infer import quantize
    src = inspect.getsource(quantize.perplexity)
    assert ".float()" in src
    assert 'reduction="sum"' in src


def test_perplexity_reports_non_finite_logits(model, eval_ids):
    out = perplexity(model, eval_ids, device=CPU)
    assert out["tokens"] > 0
    assert "non_finite_logits" in out
    assert math.isfinite(out["nll"])


def test_every_variant_is_scored_on_the_same_tokens(model, eval_ids):
    out = compare_variants(model, eval_ids, device=CPU, vocab=256,
                           bench_shape=(1, 32), repeats=3)
    scored = [v for v in out["variants"] if v["nll"] is not None]
    assert len(scored) >= 2
    assert out["eval_tokens"] == int(eval_ids.numel())


def test_compression_without_quality_is_not_called_a_win(model, eval_ids):
    """The verdict must refuse to trade size against an unmeasured quality."""
    out = compare_variants(model, eval_ids, device=CPU, vocab=256,
                           bench_shape=(1, 32), repeats=3)
    for v in out["variants"]:
        if v["supported"] and v["nll"] is None:
            assert v["verdict"].startswith("SIZE ONLY")
        if v["variant"] == "fp32":
            assert v["verdict"].startswith("REFERENCE")
            assert v["compression_vs_fp32"] == 1.0


def test_quantisation_reports_speed_alongside_size(model, eval_ids):
    """On CPU quantisation is SLOWER while being smaller; a size-only receipt
    would read as a straight win."""
    out = compare_variants(model, eval_ids, device=CPU, vocab=256,
                           bench_shape=(1, 32), repeats=3)
    nf4 = next(v for v in out["variants"] if v["variant"] == "nf4")
    assert nf4["compression_vs_fp32"] > 1.5
    assert nf4["prefill_p50_ms"] is not None
    assert nf4["speedup_vs_fp32"] is not None


def test_summary_states_the_device_and_its_limits(model, eval_ids):
    out = compare_variants(model, eval_ids, device=CPU, vocab=256,
                           bench_shape=(1, 32), repeats=3)
    assert out["on_gpu"] is False
    assert "do not predict GPU behaviour" in out["summary"]
