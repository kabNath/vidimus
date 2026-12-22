"""B8 -- inference performance measurement.

Four things make an inference benchmark wrong, and all four produce numbers
that are too good:

1. NO SYNCHRONISATION. CUDA kernel launches are asynchronous. Timing with
   time.perf_counter() around a forward pass on GPU measures how long it took
   to QUEUE the work, not to do it. Every timed region here calls
   torch.cuda.synchronize() before starting the clock and before stopping it.

2. NO WARM-UP. The first calls pay for autotuning, memory-pool growth and
   lazy module initialisation. Those costs are real but they are not the
   steady-state latency anyone deploys against, so they are measured
   separately and excluded from the reported distribution.

3. MEAN OF A SKEWED DISTRIBUTION. Latency has a long right tail. A mean hides
   it; p50/p95/p99 and the sample count do not. Every timing here reports
   quantiles and n, never a bare average.

4. THROUGHPUT THAT DOES NOT SAY WHAT IT COUNTS. Prefill and decode have
   completely different arithmetic intensity: prefill processes T tokens in
   one pass, decode produces one token per pass. A single "tokens/sec" that
   mixes them is meaningless, so they are measured and reported separately.

Nothing here reports a GPU figure unless it ran on a GPU. The device is in
every receipt and `on_gpu` is explicit.
"""

from __future__ import annotations

import gc
import statistics
import time
from dataclasses import dataclass, field, asdict

import torch


@dataclass
class Timing:
    """A latency distribution, never a single number."""
    label: str
    n: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    mean_ms: float
    stdev_ms: float
    warmup_ms: list[float]
    device: str

    def to_dict(self) -> dict:
        return asdict(self)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_calls(fn, *, device: torch.device, label: str, repeats: int = 30,
               warmup: int = 5) -> Timing:
    """Time `fn` with synchronisation on both sides of the clock.

    The warm-up calls are timed too and kept in the receipt: a warm-up that is
    not much slower than the steady state means the warm-up was insufficient,
    and that is worth seeing rather than hiding.
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    warm: list[float] = []
    for _ in range(warmup):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        warm.append((time.perf_counter() - t0) * 1000)

    samples: list[float] = []
    for _ in range(repeats):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        samples.append((time.perf_counter() - t0) * 1000)

    s = sorted(samples)

    def q(p: float) -> float:
        # Nearest-rank: with 30 samples an interpolated p99 would be invented
        # from two observations, and saying so is better than smoothing it.
        return s[min(len(s) - 1, max(0, int(round(p * len(s))) - 1))]

    return Timing(
        label=label, n=len(s), p50_ms=q(0.50), p95_ms=q(0.95), p99_ms=q(0.99),
        min_ms=s[0], max_ms=s[-1], mean_ms=statistics.fmean(s),
        stdev_ms=statistics.stdev(s) if len(s) > 1 else 0.0,
        warmup_ms=warm, device=str(device))


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
def measure_memory(fn, *, device: torch.device) -> dict:
    """Peak memory for one call.

    allocated vs reserved matters: the caching allocator reserves more than it
    hands out, so reporting only `allocated` understates what the process
    needs and only `reserved` overstates what the model uses. Both go in.

    On CPU no equivalent counter exists; the receipt says so rather than
    reporting a zero that reads like a measurement.
    """
    if device.type != "cuda":
        fn()
        return {"available": False,
                "reason": "peak-memory counters are CUDA-only; this ran on "
                          f"{device.type}, so no memory figure is reported"}
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    fn()
    torch.cuda.synchronize(device)
    return {
        "available": True,
        "baseline_allocated_mb": before / 2**20,
        "peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mb": torch.cuda.max_memory_reserved(device) / 2**20,
        "delta_allocated_mb":
            (torch.cuda.max_memory_allocated(device) - before) / 2**20,
    }


# ---------------------------------------------------------------------------
# Prefill and decode, measured apart
# ---------------------------------------------------------------------------
def benchmark_prefill(model, *, batch: int, length: int, vocab: int,
                      device: torch.device, repeats: int = 20,
                      warmup: int = 5, seed: int = 0) -> dict:
    """One forward pass over `length` tokens: the prompt-processing path."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (batch, length), generator=g).to(device)
    model.eval()

    def run():
        with torch.no_grad():
            model.logits(ids)

    t = time_calls(run, device=device, label=f"prefill b{batch} t{length}",
                   repeats=repeats, warmup=warmup)
    mem = measure_memory(run, device=device)
    tokens = batch * length
    return {
        "phase": "prefill",
        "batch": batch, "length": length, "tokens_per_call": tokens,
        "timing": t.to_dict(),
        "memory": mem,
        "tokens_per_second_p50": tokens / (t.p50_ms / 1000),
        "note": ("prefill throughput counts every prompt token processed in one "
                 "pass; it is not comparable to decode throughput, which "
                 "produces one token per pass"),
    }


def benchmark_decode(model, *, batch: int, prompt_length: int, new_tokens: int,
                     vocab: int, device: torch.device, repeats: int = 10,
                     warmup: int = 3, seed: int = 0) -> dict:
    """Greedy generation without a KV cache.

    This model has no cache, so each step re-processes the whole prefix: cost
    grows with position and the reported per-token latency is an average over
    a growing context, not a constant. A cached implementation would be
    faster, and the receipt says so rather than letting the number be read as
    the model's best case.
    """
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (batch, prompt_length), generator=g).to(device)
    model.eval()
    block = getattr(getattr(model, "p", None), "block_size", None)
    if block is not None and prompt_length + new_tokens > block:
        raise ValueError(
            f"prompt {prompt_length} + {new_tokens} new tokens exceeds "
            f"block_size {block}: the run would truncate and the measured "
            f"cost would not be the cost of generating {new_tokens} tokens")

    def run():
        with torch.no_grad():
            x = ids
            for _ in range(new_tokens):
                nxt = model.logits(x)[:, -1, :].argmax(-1, keepdim=True)
                x = torch.cat([x, nxt], dim=1)

    t = time_calls(run, device=device, label=f"decode b{batch} +{new_tokens}",
                   repeats=repeats, warmup=warmup)
    mem = measure_memory(run, device=device)
    produced = batch * new_tokens
    return {
        "phase": "decode",
        "batch": batch, "prompt_length": prompt_length,
        "new_tokens": new_tokens, "tokens_per_call": produced,
        "timing": t.to_dict(),
        "memory": mem,
        "tokens_per_second_p50": produced / (t.p50_ms / 1000),
        "ms_per_token_p50": t.p50_ms / new_tokens,
        "note": ("no KV cache: each step re-processes the whole prefix, so "
                 "per-token cost grows with position and this average "
                 "understates the first tokens and overstates the last. A "
                 "cached implementation would be faster -- this is not the "
                 "model's best achievable latency"),
    }


def sweep(model, *, vocab: int, device: torch.device,
          batches=(1, 4), lengths=(64, 256), decode_tokens: int = 16,
          repeats: int = 20) -> dict:
    """Prefill across shapes plus one decode point.

    Batch and length are swept together because throughput depends on both and
    a single shape generalises to nothing.
    """
    prefill = [benchmark_prefill(model, batch=b, length=l, vocab=vocab,
                                 device=device, repeats=repeats)
               for b in batches for l in lengths]
    block = getattr(getattr(model, "p", None), "block_size", 1024)
    dec_prompt = min(64, max(1, block - decode_tokens - 1))
    decode = benchmark_decode(model, batch=batches[0], prompt_length=dec_prompt,
                              new_tokens=decode_tokens, vocab=vocab,
                              device=device, repeats=max(3, repeats // 4))

    best = max(prefill, key=lambda r: r["tokens_per_second_p50"])
    return {
        "device": str(device),
        "on_gpu": device.type == "cuda",
        "gpu_name": (torch.cuda.get_device_name(device)
                     if device.type == "cuda" else None),
        "prefill": prefill,
        "decode": decode,
        "best_prefill": {"batch": best["batch"], "length": best["length"],
                         "tokens_per_second_p50": best["tokens_per_second_p50"]},
        "summary": (
            f"Prefill peaks at {best['tokens_per_second_p50']:,.0f} tok/s at "
            f"batch {best['batch']}, length {best['length']}; decode runs at "
            f"{decode['ms_per_token_p50']:.2f} ms/token with no KV cache. "
            f"Measured on {device.type}"
            + ("" if device.type == "cuda" else
               " -- CPU figures say nothing about GPU performance and must not "
               "be presented as deployment numbers")) + ".",
    }
