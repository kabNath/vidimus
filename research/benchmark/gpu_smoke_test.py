#!/usr/bin/env python3
"""
GPU smoke test for Project 1, Axis B.  Version 2.

PURPOSE
-------
Establish MEASURED throughput, memory headroom and checkpoint integrity on a
target GPU before any full training run is launched. The roadmap's GPU-hour
figures are planning hypotheses; this script replaces them with measurements.

WHAT THIS SCRIPT DOES NOT ESTABLISH
-----------------------------------
  * It does not validate language modelling. It trains on SYNTHETIC tokens.
    On uniformly random tokens the only correct behaviour is for the loss to
    stay near ln(vocab_size); a falling loss there would indicate memorisation
    of a finite sample, not learning. Learning capability is checked
    separately, by deliberately overfitting one fixed batch (phase 2).
  * It does not validate any model architecture choice for the real corpus.
  * Until it has actually run on the target GPU, it establishes nothing about
    that GPU. Reported projections are explicitly labelled as derived.

PHASES (each can be run alone; all but phase 3 run on CPU)
----------------------------------------------------------
  1 functional   causal-mask integrity, input/target shift, determinism,
                 checkpoint round-trip including RNG and optimiser state
  2 learning     overfit one fixed batch; loss must fall well below ln(V)
  3 throughput   timed steps on GPU; tokens/s, TFLOP/s, MFU estimate
  4 stability    numerical behaviour during phase 3 (finite, bounded)
  5 resume       train k steps, checkpoint, train m more; reload and repeat
                 the same m steps; losses must match bit-for-bit on CPU

USAGE
-----
    python gpu_smoke_test.py --phases 1,2 --preset tiny --device cpu
    python gpu_smoke_test.py --preset 124m
    python gpu_smoke_test.py --preset 124m --peak-tflops 165.2
    python gpu_smoke_test.py --self-test          # phases 1,2,5 on CPU, tiny

Requires torch. Nothing is downloaded; nothing outside --out-root is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from research.safe_load import load_checkpoint

# ---------------------------------------------------------------------------
# Peak compute references.
#
# Every entry is DENSE (no structured sparsity) BF16 TENSOR-CORE throughput
# with FP32 ACCUMULATE, which is the path mixed-precision training actually
# takes. Getting this wrong by 2x is easy: for the RTX 4090, 82.6 TFLOP/s is
# the *non-tensor* FP32 shader figure and 330.4 is the *sparse* tensor figure;
# neither is the right denominator for a training MFU.
#
# Sources: NVIDIA Ada GPU Architecture whitepaper (4090); NVIDIA datasheets
# (A100, H100). Verify against your own card's whitepaper before quoting an
# MFU, and override with --peak-tflops when in doubt.
#
# Note: third-party kernel modules exist that lift the FP32-accumulate cap on
# GeForce cards (~2x). If one is installed, these references are too low and
# the reported MFU is correspondingly too high. The script cannot detect this.
# ---------------------------------------------------------------------------
PEAK_BF16_FP32ACC_DENSE_TFLOPS: dict[str, float] = {
    "4090": 165.2,
    "A100": 312.0,
    "H100": 989.0,
}

LN = math.log


@dataclass
class Preset:
    n_layer: int
    n_head: int
    n_embd: int
    block_size: int
    vocab_size: int = 50304
    note: str = ""


# Presets are named by their TOTAL parameter count at the default vocabulary,
# which is the convention GPT-2 uses ("GPT-2 124M" counts embeddings).
#
# The roadmap's "10M / 33M / 124M ladder" cannot be realised at a 50k
# vocabulary: the token embedding alone is 19.3M parameters at d=384. At this
# vocabulary the three rungs are 30.1M / 57.5M / 124.4M by total, or 10.6M / 25.2M /
# 84.9M by the non-embedding count 12*L*d^2 that scaling work usually means.
# Both numbers are reported for every run; pick a smaller --vocab-size if you
# want small TOTALS instead.
PRESETS: dict[str, Preset] = {
    "tiny": Preset(2, 2, 64, 32, vocab_size=256,
                   note="CPU self-test only; not a scaling rung"),
    "30m":  Preset(6, 6, 384, 512,
                   note="rung 1; 10.6M non-embedding"),
    "57m":  Preset(10, 8, 512, 512,
                   note="rung 2; 57.50M total, 31.5M non-embedding"),
    "124m": Preset(12, 12, 768, 1024,
                   note="rung 3; GPT-2 small geometry, 84.9M non-embedding"),
    "355m": Preset(24, 16, 1024, 1024,
                   note="stretch; GPT-2 medium geometry, 302M non-embedding"),
}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, p: Preset):
        super().__init__()
        self.ln1 = nn.LayerNorm(p.n_embd)
        self.attn = nn.MultiheadAttention(p.n_embd, p.n_head,
                                          batch_first=True, bias=False)
        self.ln2 = nn.LayerNorm(p.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(p.n_embd, 4 * p.n_embd, bias=False),
            nn.GELU(),
            nn.Linear(4 * p.n_embd, p.n_embd, bias=False),
        )

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    """Decoder-only Transformer with weight-tied head."""

    def __init__(self, p: Preset):
        super().__init__()
        self.p = p
        self.tok = nn.Embedding(p.vocab_size, p.n_embd)
        self.pos = nn.Embedding(p.block_size, p.n_embd)
        self.blocks = nn.ModuleList([Block(p) for _ in range(p.n_layer)])
        self.ln_f = nn.LayerNorm(p.n_embd)
        self.head = nn.Linear(p.n_embd, p.vocab_size, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init_weights)
        # GPT-2 residual scaling: the output projection of every residual
        # branch is scaled by 1/sqrt(2*n_layer) so the residual stream does
        # not grow with depth.
        scale = (2 * p.n_layer) ** -0.5
        for blk in self.blocks:
            with torch.no_grad():
                blk.attn.out_proj.weight.mul_(scale)
                blk.mlp[2].weight.mul_(scale)

    @staticmethod
    def _init_weights(mod: nn.Module) -> None:
        """GPT-2 initialisation.

        torch's default for nn.Embedding is N(0, 1). With a tied head that
        makes the initial logits enormous and the untrained loss far above
        ln(V) — the functional test in phase 1 catches exactly this.
        """
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        elif isinstance(mod, nn.MultiheadAttention):
            if mod.in_proj_weight is not None:
                nn.init.normal_(mod.in_proj_weight, mean=0.0, std=0.02)
            nn.init.normal_(mod.out_proj.weight, mean=0.0, std=0.02)

    def logits(self, idx: torch.Tensor) -> torch.Tensor:
        _, t = idx.shape
        if t > self.p.block_size:
            raise ValueError(f"sequence length {t} exceeds block_size {self.p.block_size}")
        pos = torch.arange(t, device=idx.device)
        x = self.tok(idx) + self.pos(pos)
        # -inf above the diagonal: position t attends to 0..t inclusive.
        mask = torch.triu(torch.full((t, t), float("-inf"), device=idx.device,
                                     dtype=x.dtype), diagonal=1)
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.ln_f(x))

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """Next-token prediction loss.

        `seq` has length block_size + 1. Inputs are seq[:, :-1] and targets are
        seq[:, 1:], so position t predicts the token at t+1 and never sees it.
        """
        if seq.size(1) < 2:
            raise ValueError("sequence must hold at least 2 tokens to shift")
        x, y = seq[:, :-1].contiguous(), seq[:, 1:].contiguous()
        lg = self.logits(x)
        return F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1))


def param_counts(model: TinyGPT) -> dict[str, int]:
    p = model.p
    total = sum(q.numel() for q in model.parameters())
    tok_emb = model.tok.weight.numel()
    pos_emb = model.pos.weight.numel()
    return {
        "total": total,
        "token_embedding": tok_emb,
        "position_embedding": pos_emb,
        "embedding_total": tok_emb + pos_emb,
        # The count scaling work means by "N": 12 * n_layer * n_embd^2.
        "non_embedding_12Ld2": 12 * p.n_layer * p.n_embd ** 2,
        # Empirical non-embedding: everything that is not an embedding table.
        # Equals the above up to LayerNorm parameters.
        "non_embedding_measured": total - tok_emb - pos_emb,
        "head_is_tied": True,
    }


def flops_per_token(p: Preset, counts: dict[str, int]) -> tuple[float, str]:
    """Approximate forward+backward FLOPs per token.

    N here is total parameters MINUS the positional embedding only. The TOKEN
    embedding is counted, because weight tying makes it the output head: a
    d x V matmul executed on every token. Excluding it is a real error, not a
    convention — at d=768, V=50304 the head is about 27% of per-token FLOPs,
    and at d=384 it is nearly 60%.

    6*N covers those matmuls (2 for forward, 4 for backward). The second term
    is the attention score/value product, which 6*N omits and which matters at
    long context. Both are the standard approximations (Kaplan et al.,
    nanoGPT); they ignore LayerNorm, GELU, softmax, the optimiser and all
    memory traffic. The resulting MFU is an estimate carrying perhaps 10-15%
    of model error, not a measurement.
    """
    n_flops = counts["total"] - counts["position_embedding"]
    dense = 6 * n_flops
    attn = 12 * p.n_layer * p.n_embd * p.block_size
    return dense + attn, ("6*(total - positional_embedding) + 12*L*d*T; "
                          "tied token embedding counted as the output head")


def peak_reference(device_name: str, override: float | None) -> tuple[float | None, str]:
    if override is not None:
        return override, "user-supplied via --peak-tflops"
    for key, val in PEAK_BF16_FP32ACC_DENSE_TFLOPS.items():
        if key.lower() in device_name.lower():
            return val, f"built-in table: {key}, dense BF16 tensor, FP32 accumulate"
    return None, "no reference for this device; pass --peak-tflops to get an MFU estimate"


def make_optimizer(model: nn.Module, lr: float, device: torch.device):
    # fused AdamW is CUDA-only.
    kw = {"fused": True} if device.type == "cuda" else {}
    return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                             weight_decay=0.1, **kw)


def batch(gen: torch.Generator, p: Preset, bs: int, device: torch.device):
    """A batch of block_size+1 synthetic tokens, drawn from an explicit RNG."""
    return torch.randint(0, p.vocab_size, (bs, p.block_size + 1),
                         generator=gen, device=device)


# ---------------------------------------------------------------------------
# Phase 1 — functional tests (CPU-capable)
# ---------------------------------------------------------------------------
def phase_functional(p: Preset, device: torch.device, seed: int) -> dict:
    out: dict = {"checks": {}}
    torch.manual_seed(seed)
    model = TinyGPT(p).to(device).eval()

    # 1a. Causal-mask integrity: changing a token at position j must not change
    #     the logits at any position i < j.
    g = torch.Generator(device=device).manual_seed(seed)
    seq = batch(g, p, 2, device)
    x = seq[:, :-1]
    with torch.no_grad():
        base = model.logits(x)
        j = x.size(1) - 1
        x2 = x.clone()
        x2[:, j] = (x2[:, j] + 1) % p.vocab_size
        pert = model.logits(x2)
        past_delta = (base[:, :j] - pert[:, :j]).abs().max().item()
        at_j_delta = (base[:, j] - pert[:, j]).abs().max().item()
    out["checks"]["causal_mask_past_unchanged"] = {
        "max_abs_delta_before_j": past_delta,
        "pass": past_delta < 1e-5,
    }
    out["checks"]["causal_mask_position_j_changed"] = {
        "max_abs_delta_at_j": at_j_delta,
        "pass": at_j_delta > 1e-6,  # a no-op here would mean the token is ignored
    }

    # 1b. Shift correctness: the loss must be computed on seq[:,1:] given
    #     seq[:,:-1]. A model fed (x, x) can copy the input and reach ~0 loss;
    #     with the correct shift on random tokens it cannot beat ln(V).
    with torch.no_grad():
        loss = model(seq).item()
    expected = LN(p.vocab_size)
    out["checks"]["untrained_loss_near_ln_vocab"] = {
        "loss": loss, "ln_vocab": expected,
        "abs_error": abs(loss - expected),
        "pass": abs(loss - expected) < 0.5,
    }

    # 1c. Determinism: same seed, same loss.
    torch.manual_seed(seed)
    m2 = TinyGPT(p).to(device).eval()
    with torch.no_grad():
        l2 = m2(seq).item()
    out["checks"]["init_determinism"] = {
        "delta": abs(loss - l2), "pass": abs(loss - l2) == 0.0,
    }

    # 1d. Checkpoint round-trip: model + optimiser + RNG state.
    model.train()
    opt = make_optimizer(model, 1e-3, device)
    g2 = torch.Generator(device=device).manual_seed(seed + 1)
    for _ in range(3):
        loss = model(batch(g2, p, 2, device))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    ck = {
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "data_rng": g2.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else None),
        "preset": asdict(p),
    }
    m3 = TinyGPT(p).to(device)
    m3.load_state_dict(ck["model"])
    o3 = make_optimizer(m3, 1e-3, device)
    o3.load_state_dict(ck["opt"])
    g3 = torch.Generator(device=device)
    g3.set_state(ck["data_rng"])

    same_params = all(
        torch.equal(a, b) for a, b in zip(model.state_dict().values(),
                                          m3.state_dict().values())
    )
    # optimiser state: step counts and exp_avg tensors must match
    s1 = opt.state_dict()["state"]
    s2 = o3.state_dict()["state"]
    same_opt = s1.keys() == s2.keys() and all(
        torch.equal(s1[k]["exp_avg"], s2[k]["exp_avg"]) for k in s1
    )
    same_rng = torch.equal(g2.get_state(), g3.get_state())
    out["checks"]["checkpoint_roundtrip"] = {
        "model_state_identical": same_params,
        "optimiser_exp_avg_identical": same_opt,
        "data_rng_identical": same_rng,
        "pass": same_params and same_opt and same_rng,
    }

    out["pass"] = all(c["pass"] for c in out["checks"].values())
    return out


# ---------------------------------------------------------------------------
# Phase 2 — learning sanity (CPU-capable)
# ---------------------------------------------------------------------------
def phase_learning(p: Preset, device: torch.device, seed: int, steps: int) -> dict:
    """Overfit ONE fixed batch. This is the only learning claim made here.

    On a fixed batch the model must drive the loss well below ln(V) by pure
    memorisation. Failure means the training step itself is broken. Success
    says nothing about language modelling.
    """
    torch.manual_seed(seed)
    model = TinyGPT(p).to(device).train()
    opt = make_optimizer(model, 3e-3, device)
    g = torch.Generator(device=device).manual_seed(seed)
    fixed = batch(g, p, 4, device)

    ln_v = LN(p.vocab_size)
    losses = []
    for _ in range(steps):
        loss = model(fixed)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())

    final = statistics.mean(losses[-5:])
    return {
        "fixed_batch_overfit": {
            "steps": steps,
            "loss_first": round(losses[0], 4),
            "loss_final_mean5": round(final, 4),
            "ln_vocab": round(ln_v, 4),
            "reduction_vs_ln_vocab": round(ln_v - final, 4),
            # a working training step memorises a 4-sequence batch easily
            "pass": final < ln_v * 0.5 and all(math.isfinite(v) for v in losses),
        },
        "interpretation": (
            "Overfitting a fixed batch proves the forward/backward/optimiser "
            "path works. It is NOT evidence of language learning: the data is "
            "synthetic and the model is memorising it."
        ),
        "pass": final < ln_v * 0.5 and all(math.isfinite(v) for v in losses),
    }


# ---------------------------------------------------------------------------
# Phase 5 — real resumption (CPU-capable)
# ---------------------------------------------------------------------------
def phase_resume(p: Preset, device: torch.device, seed: int,
                 k: int, m: int, ckpt_dir: Path,
                 autocast_dtype: torch.dtype | None = None,
                 repeats: int = 1,
                 backend_mode: str = "performance") -> dict:
    """Train k steps, checkpoint, train m more. Reload, repeat the same m.

    Compares the loss of every one of the m steps. Identical sequences mean
    model, optimiser and data RNG were all restored.
    """
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / "resume_probe.pt"

    torch.manual_seed(seed)
    model = TinyGPT(p).to(device).train()
    opt = make_optimizer(model, 1e-3, device)
    g = torch.Generator(device=device).manual_seed(seed)

    def run(n, mdl, optim, gen):
        out = []
        for _ in range(n):
            if autocast_dtype is not None:
                with torch.autocast(device.type, dtype=autocast_dtype):
                    loss = mdl(batch(gen, p, 2, device))
            else:
                loss = mdl(batch(gen, p, 2, device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            optim.step()
            optim.zero_grad(set_to_none=True)
            out.append(loss.item())
        return out

    run(k, model, opt, g)
    t0 = time.perf_counter()
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "data_rng": g.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": (torch.cuda.get_rng_state_all()
                             if torch.cuda.is_available() else None),
                "step": k, "preset": asdict(p), "seed": seed,
                "autocast_dtype": str(autocast_dtype) if autocast_dtype else None},
               path)
    write_s = time.perf_counter() - t0
    size_mb = path.stat().st_size / 1e6

    reference = run(m, model, opt, g)

    replays: list[dict] = []
    for attempt in range(repeats):
        replays.append(_replay_once(path, p, device, m, run, autocast_dtype))
    # Every replay is kept, passing or not. A failed replay is evidence about
    # the execution mode; discarding it would leave the record claiming a
    # reproducibility property the runs did not show.
    per_replay = [
        {"replay": i + 1,
         "losses": [round(v, 6) for v in r["losses"]],
         "max_abs_delta": max((abs(a - b) for a, b in zip(reference, r["losses"])),
                              default=0.0),
         "load_s": r["load_s"]}
        for i, r in enumerate(replays)
    ]
    deltas_all = [r["max_abs_delta"] for r in per_replay]
    worst = max(deltas_all) if deltas_all else 0.0

    # Tolerance is a property of the execution mode, never of the observed
    # deltas. It is NOT widened to accommodate a failure: a performance-mode
    # run that exceeds 1e-5 is reported as a failure of bitwise resumption in
    # that mode, which is the true finding.
    if device.type == "cpu" or backend_mode == "reproducibility":
        tol = 0.0
    else:
        tol = 1e-5

    n = len(deltas_all)
    exceed = sum(1 for d in deltas_all if d > tol)
    # Clopper-Pearson upper bound for 0 of n, closed form: 1 - alpha**(1/n).
    bound = (1.0 - 0.05 ** (1.0 / n)) if (n and exceed == 0) else None

    out = {
        "backend_mode": backend_mode,
        "steps_before_checkpoint": k,
        "steps_compared": m,
        "replays": n,
        "checkpoint_mb": round(size_mb, 2),
        "write_s": round(write_s, 3),
        "reference_losses": [round(v, 6) for v in reference],
        "per_replay": per_replay,
        "deltas": deltas_all,
        "max_abs_delta": worst,
        "min_abs_delta": min(deltas_all) if deltas_all else 0.0,
        "tolerance": tol,
        "replays_exceeding_tolerance": exceed,
        "precision": (str(autocast_dtype) if autocast_dtype else "fp32 (no autocast)"),
        "rng_states_restored": ["data_generator", "torch_cpu"] + (
            ["cuda_all_devices"] if torch.cuda.is_available() else []),
        "pass": worst <= tol,
    }
    if bound is not None:
        out["exceedance_rate_upper_bound_95"] = round(bound, 4)
        out["bound_interpretation"] = (
            f"{n} clean replay(s) place the 95% upper bound on the rate of "
            f"exceeding {tol:g} at {bound:.1%}. This bounds the rate, not the "
            f"worst-case magnitude, and says nothing about cross-process or "
            f"cross-driver replay.")
    else:
        out["bound_interpretation"] = (
            f"{exceed} of {n} replay(s) exceeded {tol:g}; the observed deltas "
            f"characterise the magnitude for this configuration only. With "
            f"n={n} no useful bound on the exceedance rate follows, in either "
            f"direction.")
    out["caveat"] = (
        "Same-process replay. It shows model, optimiser and RNG restoration "
        "are faithful; it does not prove bit-identical resumption across "
        "processes, drivers or library versions, where kernel selection and "
        "cuBLAS workspace can differ even in reproducibility mode.")
    return out


def _replay_once(path: Path, p: Preset, device: torch.device, m: int,
                 run, autocast_dtype: torch.dtype | None) -> dict:
    """Reload the checkpoint into fresh objects and replay m steps."""
    t0 = time.perf_counter()
    # map_location="cpu", NOT the device. RNG states are ByteTensors that
    # torch.set_rng_state and torch.cuda.set_rng_state_all require on the CPU:
    # loading them straight onto CUDA makes restoration raise. Weights and
    # optimiser state are moved by load_state_dict, which copies into the
    # destination parameters, so nothing is lost by staging through the CPU.
    ck = load_checkpoint(path)
    load_s = time.perf_counter() - t0
    m2 = TinyGPT(Preset(**ck["preset"])).to(device).train()
    m2.load_state_dict(ck["model"])          # copies CPU tensors into device params
    o2 = make_optimizer(m2, 1e-3, device)
    o2.load_state_dict(ck["opt"])            # moves state to each param's device
    g2 = torch.Generator(device=device)
    g2.set_state(ck["data_rng"].cpu())
    torch.set_rng_state(ck["torch_rng"].cpu())
    # CUDA keeps its own per-device generators; restoring only the CPU state
    # leaves dropout and any CUDA-side sampling on a different stream.
    if ck.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in ck["cuda_rng"]])
    return {"losses": run(m, m2, o2, g2), "load_s": round(load_s, 3)}


# ---------------------------------------------------------------------------
# Phases 3 and 4 — throughput and stability (GPU)
# ---------------------------------------------------------------------------
def fit_batch_size(p: Preset, device: torch.device, cap: int) -> tuple[int, list[dict]]:
    """Largest power-of-two batch that survives a COMPLETE optimiser step.

    A forward+backward alone under-reports memory: AdamW allocates exp_avg and
    exp_avg_sq lazily on the first step(), adding 8 bytes per parameter. The
    probe therefore runs two full steps.
    """
    trace, best = [], 0
    for bs in [1, 2, 4, 8, 16, 32, 64][: int(math.log2(cap)) + 1]:
        model = opt = None
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = TinyGPT(p).to(device).train()
            opt = make_optimizer(model, 1e-4, device)
            g = torch.Generator(device=device).manual_seed(0)
            for _ in range(2):  # 2 steps: optimiser state exists by the second
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(batch(g, p, bs, device))
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            trace.append({"batch_size": bs, "ok": True,
                          "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
            best = bs
        except torch.cuda.OutOfMemoryError:
            trace.append({"batch_size": bs, "ok": False, "reason": "OOM"})
            break
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            trace.append({"batch_size": bs, "ok": False, "reason": "OOM (RuntimeError)"})
            break
        finally:
            del model, opt
            torch.cuda.empty_cache()
    return best, trace


def phase_throughput(p: Preset, device: torch.device, seed: int, steps: int,
                     warmup: int, bs: int, peak: float | None) -> dict:
    torch.manual_seed(seed)
    model = TinyGPT(p).to(device).train()
    opt = make_optimizer(model, 3e-4, device)
    g = torch.Generator(device=device).manual_seed(seed)
    counts = param_counts(model)
    fpt, fpt_formula = flops_per_token(p, counts)

    torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    for i in range(steps):
        seq = batch(g, p, bs, device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(seq)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        losses.append(loss.item())
        if i >= warmup:
            times.append(dt)

    med = statistics.median(times)
    qs = statistics.quantiles(times, n=4) if len(times) >= 4 else [med, med, med]
    tok_per_step = bs * p.block_size
    tok_s = tok_per_step / med
    tflops = fpt * tok_per_step / med / 1e12
    mfu = tflops / peak if peak else None

    ln_v = LN(p.vocab_size)
    finite = all(math.isfinite(v) for v in losses)
    drift = statistics.mean(losses[-10:]) - statistics.mean(losses[:10])

    return {
        "throughput": {
            "batch_size": bs, "steps": steps, "warmup_excluded": warmup,
            "step_ms_median": round(med * 1000, 2),
            "step_ms_p25": round(qs[0] * 1000, 2),
            "step_ms_p75": round(qs[2] * 1000, 2),
            "tokens_per_second": round(tok_s, 1),
            "achieved_tflops": round(tflops, 2),
            "flops_per_token": fpt,
            "flops_model": fpt_formula,
            "peak_reference_tflops": peak,
            "mfu_estimate": round(mfu, 4) if mfu else None,
            "mfu_caveat": (
                "Estimate, not a measurement: achieved TFLOP/s comes from an "
                "approximate analytic FLOP model, and the denominator is a "
                "vendor peak figure. Both carry error."
            ),
            "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
        },
        "stability": {
            "all_losses_finite": finite,
            "loss_first10_mean": round(statistics.mean(losses[:10]), 4),
            "loss_last10_mean": round(statistics.mean(losses[-10:]), 4),
            "ln_vocab": round(ln_v, 4),
            "drift": round(drift, 4),
            "expected": (
                "On uniformly random tokens the loss should sit near ln(V) and "
                "stay there. A large fall would indicate memorisation of the "
                "synthetic sample; a rise or non-finite value indicates "
                "numerical trouble."
            ),
            "pass": finite and abs(statistics.mean(losses[-10:]) - ln_v) < 1.0,
        },
        "pass": finite,
    }


# ---------------------------------------------------------------------------
# Execution mode
#
# Two modes, deliberately separate, because they answer different questions and
# a number from one must never be reported as if it came from the other:
#
#   performance    -- the standard benchmark. Fast kernels, TF32 and cuDNN
#                     autotuning on. This is the mode whose throughput and MFU
#                     figures mean anything. Bitwise resumption is NOT expected
#                     here, and a resume delta of order 1e-4 is a property of
#                     the mode, not a defect to be hidden by a wider tolerance.
#
#   reproducibility -- deterministic algorithms, autotuning off, cuBLAS given a
#                     fixed workspace. Resumption is expected to be bit-exact
#                     (tolerance 0.0). Throughput measured here is a DIFFERENT
#                     quantity from the benchmark figure and is labelled as
#                     such in the results.
#
# CUBLAS_WORKSPACE_CONFIG must be set before the CUDA context is created, so
# the caller is told to re-exec rather than being silently given a half-applied
# configuration.
# ---------------------------------------------------------------------------
DETERMINISM_ENV = "CUBLAS_WORKSPACE_CONFIG"
DETERMINISM_ENV_VALUES = (":4096:8", ":16:8")


def configure_backend(mode: str) -> dict:
    """Apply the execution mode and return exactly what was applied.

    Returns a metadata dict recorded verbatim in the results. Every field is
    read back from torch after the change, not assumed from what was requested:
    a flag that silently failed to apply would otherwise be recorded as set.
    """
    requested = mode
    warnings: list[str] = []

    if mode == "reproducibility":
        env_value = os.environ.get(DETERMINISM_ENV)
        if env_value not in DETERMINISM_ENV_VALUES:
            warnings.append(
                f"{DETERMINISM_ENV} is {env_value!r}, not one of "
                f"{DETERMINISM_ENV_VALUES}. cuBLAS GEMMs on CUDA >= 10.2 are "
                f"then not guaranteed deterministic. This variable is read when "
                f"the CUDA context is created, so setting it here would be too "
                f"late: re-run with it set in the environment.")
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    elif mode == "performance":
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = True
    else:
        raise ValueError(f"unknown mode {mode!r}")

    # Read back, do not assume.
    applied = {
        "mode": requested,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        f"env_{DETERMINISM_ENV}": os.environ.get(DETERMINISM_ENV),
        "cuda_context_already_initialised": torch.cuda.is_initialized(),
        "warnings": warnings,
    }
    if mode == "reproducibility" and not applied["deterministic_algorithms"]:
        warnings.append("deterministic algorithms did not take effect")
    return applied


def environment(backend: dict | None = None) -> dict:
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "hostname_sha256": hashlib.sha256(
            platform.node().encode()).hexdigest(),   # identifies the box without naming it
    }
    if torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        env.update({
            "device_name": pr.name,
            "capability": f"sm_{pr.major}{pr.minor}",
            "total_vram_gb": round(pr.total_memory / 1e9, 2),
            "multi_processor_count": pr.multi_processor_count,
            "driver": torch.version.cuda,
            "bf16_supported": torch.cuda.is_bf16_supported(),
        })
    if backend is not None:
        env["backend"] = backend
    return env


LIMITATIONS = [
    "Synthetic uniformly-random tokens. No conclusion about language modelling.",
    "MFU is an estimate: analytic FLOP model (±10-15%) over a vendor peak figure.",
    "Peak references assume dense BF16 tensor cores with FP32 accumulate; a "
    "third-party FP32-accumulate unlock would invalidate them.",
    "Single GPU, single process. Says nothing about multi-GPU scaling.",
    "Throughput measured with one batch size and one context length.",
    "Projections assume the measured step time holds for a whole run; they "
    "exclude data loading, evaluation, checkpointing and any thermal throttling.",
    "Phases 1, 2 and 5 validate the training machinery, not the model design.",
    "Performance mode and reproducibility mode measure different quantities. "
    "A throughput figure from reproducibility mode is the cost of determinism, "
    "not the benchmark; the results mark which mode produced each figure.",
    "A clean resume replay bounds the RATE of exceeding the tolerance, not the "
    "worst-case magnitude, and only for this process, driver and library "
    "version. Bit-exactness across processes is not tested by any phase here.",
    "Deterministic algorithms change kernel selection and workspace, so both "
    "throughput and peak VRAM can differ from performance mode; at a batch "
    "size fitted in performance mode a deterministic kernel may not fit.",
]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS), default="124m")
    ap.add_argument("--phases", default="1,2,3,4,5",
                    help="comma-separated subset of 1,2,3,4,5")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto-fit")
    ap.add_argument("--max-batch-size", type=int, default=32)
    ap.add_argument("--overfit-steps", type=int, default=150)
    ap.add_argument("--resume-k", type=int, default=5)
    ap.add_argument("--resume-m", type=int, default=5)
    ap.add_argument("--resume-replays", type=int, default=1, metavar="N",
                    help="replay the checkpoint N times (default 1). Each "
                         "replay is recorded, passing or not. With all N "
                         "clean, the results carry the 95%% upper bound on "
                         "the exceedance rate: 59 replays are needed to put "
                         "it under 5%%, 299 under 1%%.")
    ap.add_argument("--mode", choices=["performance", "reproducibility"],
                    default="performance",
                    help="performance (default): fast kernels, TF32 and cuDNN "
                         "autotuning on; the mode whose throughput figures are "
                         "the benchmark. reproducibility: deterministic "
                         "algorithms, autotuning off, resume tolerance 0.0; "
                         "its throughput is a different quantity and is "
                         "labelled as such. Set CUBLAS_WORKSPACE_CONFIG=:4096:8 "
                         "in the environment before this process starts.")
    ap.add_argument("--vocab-size", type=int, default=0, help="0 = preset default")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--peak-tflops", type=float, default=None)
    ap.add_argument("--out-root", type=Path, default=Path("smoke_runs"))
    ap.add_argument("--self-test", action="store_true",
                    help="phases 1,2,5 on CPU with the tiny preset")
    args = ap.parse_args()

    if args.self_test:
        args.preset, args.phases, args.device = "tiny", "1,2,5", "cpu"

    # --- argument validation ------------------------------------------------
    try:
        phases = sorted({int(x) for x in args.phases.split(",") if x.strip()})
    except ValueError:
        print("ERROR: --phases must be comma-separated integers", file=sys.stderr)
        return 2
    if not phases or any(p not in (1, 2, 3, 4, 5) for p in phases):
        print("ERROR: --phases must be a subset of 1,2,3,4,5", file=sys.stderr)
        return 2
    for name, val in (("--steps", args.steps), ("--overfit-steps", args.overfit_steps),
                      ("--resume-k", args.resume_k), ("--resume-m", args.resume_m)):
        if val < 1:
            print(f"ERROR: {name} must be >= 1", file=sys.stderr)
            return 2
    if args.warmup < 0 or args.warmup >= args.steps:
        print("ERROR: --warmup must be >= 0 and < --steps", file=sys.stderr)
        return 2
    if args.batch_size < 0 or args.max_batch_size < 1:
        print("ERROR: batch sizes must be positive", file=sys.stderr)
        return 2
    if args.vocab_size and args.vocab_size < 2:
        print("ERROR: --vocab-size must be >= 2", file=sys.stderr)
        return 2

    if args.device == "auto":
        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev_str = args.device
    if dev_str == "cuda" and not torch.cuda.is_available():
        print("ERROR: --device cuda requested but no CUDA device is visible.",
              file=sys.stderr)
        return 2
    device = torch.device(dev_str)

    gpu_phases = [p for p in phases if p in (3, 4)]
    if gpu_phases and device.type != "cuda":
        print(f"NOTE: phases {gpu_phases} need CUDA; skipping them on {dev_str}.")
        phases = [p for p in phases if p not in (3, 4)]
        if not phases:
            print("Nothing left to run.")
            return 2

    preset = PRESETS[args.preset]
    if args.vocab_size:
        preset = Preset(**{**asdict(preset), "vocab_size": args.vocab_size})

    # --- unique output directory; never overwrite ---------------------------
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.out_root / f"{stamp}_{args.preset}_{dev_str}"
    n = 1
    while out_dir.exists():
        n += 1
        out_dir = args.out_root / f"{stamp}_{args.preset}_{dev_str}_{n}"
    out_dir.mkdir(parents=True)

    # Apply the execution mode before any CUDA work, and record what actually
    # took effect rather than what was asked for.
    backend = configure_backend(args.mode)
    if backend["warnings"]:
        for w in backend["warnings"]:
            print(f"  [mode] WARNING: {w}")
    print(f"  [mode] {args.mode}: deterministic_algorithms="
          f"{backend['deterministic_algorithms']}, "
          f"cudnn_benchmark={backend['cudnn_benchmark']}, "
          f"matmul_tf32={backend['matmul_allow_tf32']}, "
          f"{DETERMINISM_ENV}={backend['env_' + DETERMINISM_ENV]!r}")

    env = environment(backend)
    peak, peak_src = (peak_reference(env.get("device_name", ""), args.peak_tflops)
                      if device.type == "cuda" else (args.peak_tflops, "n/a on CPU"))

    probe = TinyGPT(preset)
    counts = param_counts(probe)
    del probe

    print("=" * 70)
    print(f"preset            : {args.preset}  ({preset.note})")
    print(f"geometry          : L={preset.n_layer} d={preset.n_embd} "
          f"heads={preset.n_head} T={preset.block_size} V={preset.vocab_size}")
    print(f"total parameters  : {counts['total'] / 1e6:.2f}M")
    print(f"  embeddings      : {counts['embedding_total'] / 1e6:.2f}M "
          f"(token {counts['token_embedding'] / 1e6:.2f}M, tied to the head)")
    print(f"  non-embedding   : {counts['non_embedding_measured'] / 1e6:.2f}M "
          f"measured / {counts['non_embedding_12Ld2'] / 1e6:.2f}M as 12*L*d^2")
    print(f"device            : {dev_str}" +
          (f"  {env.get('device_name')}" if device.type == "cuda" else ""))
    print(f"peak reference    : {peak}  ({peak_src})")
    print(f"output            : {out_dir}")
    print("=" * 70)

    results: dict = {
        "schema": "gpu-smoke-test/2",
        "environment": env,
        "preset_name": args.preset,
        "preset": asdict(preset),
        "arguments": {k: (str(v) if isinstance(v, Path) else v)
                      for k, v in vars(args).items()},
        "parameter_counts": counts,
        "peak_reference_tflops": peak,
        "peak_reference_source": peak_src,
        "phases_run": phases,
        "limitations": LIMITATIONS,
        "phases": {},
    }

    if 1 in phases:
        print("\n[phase 1] functional tests")
        r = phase_functional(preset, device, args.seed)
        results["phases"]["functional"] = r
        for name, c in r["checks"].items():
            print(f"  {'PASS' if c['pass'] else 'FAIL'}  {name}")

    if 2 in phases:
        print("\n[phase 2] learning sanity (overfit one fixed batch)")
        r = phase_learning(preset, device, args.seed, args.overfit_steps)
        results["phases"]["learning"] = r
        o = r["fixed_batch_overfit"]
        print(f"  loss {o['loss_first']:.3f} -> {o['loss_final_mean5']:.3f} "
              f"(ln V = {o['ln_vocab']:.3f})   {'PASS' if o['pass'] else 'FAIL'}")

    if 5 in phases:
        print("\n[phase 5] checkpoint and true resumption")
        # Resumption is validated under the SAME precision path training uses:
        # bf16 autocast on CUDA, full fp32 on CPU.
        ac = torch.bfloat16 if device.type == "cuda" else None
        r = phase_resume(preset, device, args.seed, args.resume_k, args.resume_m,
                         out_dir / "ckpt", autocast_dtype=ac,
                         repeats=max(1, args.resume_replays),
                         backend_mode=args.mode)
        r["precision"] = str(ac) if ac else "fp32 (no autocast)"
        results["phases"]["resume"] = r
        print(f"  {args.resume_m} steps x {r['replays']} replay(s), "
              f"max |delta| = {r['max_abs_delta']:.3e} "
              f"(tol {r['tolerance']:g}, mode {r['backend_mode']})   "
              f"{'PASS' if r['pass'] else 'FAIL'}")
        if r["replays_exceeding_tolerance"]:
            print(f"    {r['replays_exceeding_tolerance']} of {r['replays']} "
                  f"replay(s) exceeded the tolerance; all deltas are recorded")
        print(f"    {r['bound_interpretation']}")

    if 3 in phases or 4 in phases:
        bs = args.batch_size
        fit_trace = []
        if not bs:
            print("\n[phase 3] fitting batch size (complete optimiser steps)")
            bs, fit_trace = fit_batch_size(preset, device, args.max_batch_size)
            if bs == 0:
                print("  FAIL: batch size 1 does not fit on this device.")
                results["phases"]["throughput"] = {"pass": False,
                                                   "reason": "OOM at batch size 1",
                                                   "fit_trace": fit_trace}
                (out_dir / "results.json").write_text(json.dumps(results, indent=2))
                return 1
            for t in fit_trace:
                print(f"    bs={t['batch_size']:3d}  " +
                      (f"ok, peak {t['peak_gb']} GB" if t["ok"] else t["reason"]))
        print(f"\n[phase 3/4] throughput and stability at batch size {bs}")
        r = phase_throughput(preset, device, args.seed, args.steps, args.warmup,
                             bs, peak)
        r["throughput"]["batch_size_fit_trace"] = fit_trace
        # The mode is part of the measurement, not context around it: a
        # reproducibility-mode figure is a different quantity from the
        # benchmark and must never be quoted as the benchmark.
        r["throughput"]["backend_mode"] = args.mode
        r["throughput"]["is_benchmark_figure"] = (args.mode == "performance")
        if args.mode != "performance":
            r["throughput"]["mode_caveat"] = (
                "Measured in reproducibility mode (deterministic algorithms, "
                "no autotuning, no TF32). This is the cost of reproducibility, "
                "NOT the benchmark throughput. Compare it against a "
                "performance-mode run of the same preset and batch size.")
        results["phases"].update(r)
        t = r["throughput"]
        print(f"  mode            : {args.mode}"
              f"{'' if t['is_benchmark_figure'] else '  <- not the benchmark figure'}")
        print(f"  tokens/s        : {t['tokens_per_second']:,.0f}")
        print(f"  step (median)   : {t['step_ms_median']} ms "
              f"(IQR {t['step_ms_p25']}-{t['step_ms_p75']})")
        print(f"  achieved        : {t['achieved_tflops']} TFLOP/s")
        print(f"  MFU estimate    : "
              f"{t['mfu_estimate'] * 100:.1f}%" if t["mfu_estimate"] else
              "  MFU estimate    : n/a (no peak reference)")
        print(f"  peak VRAM       : {t['peak_vram_allocated_gb']} GB allocated, "
              f"{t['peak_vram_reserved_gb']} GB reserved")
        s = r["stability"]
        print(f"  stability       : {'PASS' if s['pass'] else 'CHECK'}  "
              f"loss {s['loss_first10_mean']:.3f} -> {s['loss_last10_mean']:.3f} "
              f"vs ln V {s['ln_vocab']:.3f}")

        # Projection from MEASURED throughput.
        toks = 20 * counts["total"]
        fpt, _ = flops_per_token(preset, counts)
        hours = fpt * toks / (t["achieved_tflops"] * 1e12) / 3600
        results["projection"] = {
            "basis": "measured step time on this device, this batch size",
            "chinchilla_tokens_20x_total_params": int(toks),
            "projected_hours": round(hours, 2),
            "caveat": "Excludes data loading, evaluation, checkpointing and throttling.",
        }
        print(f"\n  MEASURED projection: {toks / 1e9:.2f}B tokens "
              f"-> {hours:.1f} GPU-hours")

    ran = [v for v in results["phases"].values() if isinstance(v, dict) and "pass" in v]
    ok = all(v["pass"] for v in ran)
    results["overall_pass"] = ok
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 70)
    print(f"results : {out_dir / 'results.json'}")
    print(f"VERDICT : {'PASS' if ok else 'FAIL — see the failing phase above'}")
    if device.type != "cuda":
        print("NOTE    : no GPU was exercised. This run validates the training "
              "machinery only;\n          it establishes nothing about the "
              "target GPU.")
    print("=" * 70)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
