"""B8 -- quantisation measured on quality as well as size.

A compression ratio on its own is not a result. 4x smaller at twice the
perplexity is a worse model, not a better deployment, and the ratio alone
cannot tell the two apart. Every variant here reports size, quality and speed
together, and the verdict is refused when quality was not measured.

Variants:
  fp32   the reference. Every degradation is relative to this.
  fp16   half precision. Narrow exponent range: activations can overflow to
         inf where bf16 would not, so a quality check is not optional.
  bf16   same exponent range as fp32, fewer mantissa bits. Usually the safe
         choice on GPU; unsupported or emulated on many CPUs, which is
         reported rather than silently producing slow numbers.
  nf4    4-bit NormalFloat on the linear weights, from research.adapt.lora.
         Blockwise, so the receipt records the block size: a ratio quoted
         without it is not reproducible.

What this does NOT do: it does not quantise activations, and it does not claim
any variant is deployment-ready. Weight-only quantisation changes the memory
footprint and the arithmetic; whether a 4-bit model still satisfies a
conformance task is what the quality number is for, and on a small evaluation
set that number carries a wide interval.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


VARIANTS = ("fp32", "fp16", "bf16", "nf4")


def parameter_bytes(model: nn.Module) -> int:
    """Storage held by parameters and buffers, counting shared tensors once.

    A tied embedding and head share storage; counting both inflates the
    footprint by the embedding size, which at a 50k vocabulary is most of a
    small model.
    """
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        key = t.untyped_storage().data_ptr()
        if key in seen:
            continue
        seen.add(key)
        total += t.untyped_storage().nbytes()
    return total


def _dtype_supported(dtype: torch.dtype, device: torch.device) -> tuple[bool, str]:
    try:
        a = torch.ones(8, 8, dtype=dtype, device=device)
        (a @ a).sum().item()
        return True, "ok"
    except (RuntimeError, TypeError) as e:
        return False, str(e)[:120]


def make_variant(model: nn.Module, variant: str, device: torch.device, *,
                 block_size: int = 64) -> tuple[nn.Module, dict]:
    """A copy of the model in the requested precision. The original is never
    modified: a quantisation that mutated the reference would make every later
    comparison meaningless."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    m = copy.deepcopy(model).to(device).eval()
    info: dict = {"variant": variant, "block_size": None}

    if variant == "fp32":
        return m.float(), info
    if variant in ("fp16", "bf16"):
        dtype = torch.float16 if variant == "fp16" else torch.bfloat16
        ok, why = _dtype_supported(dtype, device)
        if not ok:
            info["unsupported"] = why
            return m, info
        return m.to(dtype), info

    # nf4: replace linear weights only. Embeddings stay in fp32 -- quantising
    # a tied embedding would also quantise the output head, and the receipt
    # must not claim a 4-bit model when the head drives the logits.
    #
    # nn.MultiheadAttention reads self.out_proj.weight DIRECTLY in its forward
    # and keeps q/k/v fused in a bare in_proj_weight, so swapping out_proj for
    # a module without a .weight attribute raises AttributeError mid-forward
    # and q/k/v cannot be reached at all. The attention is therefore converted
    # to four plain nn.Linear first, with the conversion's numeric equivalence
    # checked in float64 before anything is quantised: a conversion that
    # silently changed the model would make every quality number below a
    # measurement of the conversion instead of the quantisation.
    from research.adapt.lora import (NF4Linear, equivalent_to,
                                     make_attention_adaptable)
    conv = make_attention_adaptable(m)
    n_attn = conv.get("attention_modules_replaced", 0)
    if n_attn:
        eq = equivalent_to(m, copy.deepcopy(model).to(device).eval(),
                           vocab=m.tok.num_embeddings,
                           context=min(32, m.p.block_size))
        if not eq["equivalent"]:
            raise RuntimeError(
                f"making attention adaptable changed the model "
                f"({eq.get('detail', eq)}); refusing to quantise, because the "
                f"quality numbers would measure the conversion.")
        info["attention_converted"] = {
            "modules": n_attn,
            "names": conv.get("names", []),
            "equivalence": eq.get("detail", "verified in float64"),
        }

    replaced, skipped = 0, []
    head_ptr = m.tok.weight.data_ptr()
    for mod in m.modules():
        for name, child in list(mod.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            if child.weight.data_ptr() == head_ptr:
                skipped.append(name)
                continue
            if child.weight.numel() < block_size:
                skipped.append(name)
                continue
            setattr(mod, name, NF4Linear(child, block=block_size))
            replaced += 1
    info.update({"block_size": block_size, "linear_layers_quantised": replaced,
                 "skipped": sorted(set(skipped)),
                 "excluded": "token embedding and the head tied to it"})
    return m.to(device).eval(), info


@torch.no_grad()
def perplexity(model, token_ids: torch.Tensor, *, device: torch.device,
               batch_size: int = 4) -> dict:
    """Token-weighted next-token perplexity.

    Computed in float32 regardless of the model's weight dtype: accumulating
    a sum of losses in fp16 loses low-order bits and makes a degraded model
    look better than it is.
    """
    model.eval()
    total, count, overflowed = 0.0, 0, 0
    for s in range(0, len(token_ids), batch_size):
        batch = token_ids[s:s + batch_size].to(device)
        if batch.shape[1] < 2:
            continue
        logits = model.logits(batch)[:, :-1].float()
        if not torch.isfinite(logits).all():
            overflowed += int((~torch.isfinite(logits)).sum().item())
            logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                               batch[:, 1:].reshape(-1), reduction="sum")
        total += loss.item()
        count += batch[:, 1:].numel()
    if count == 0:
        raise ValueError("no sequences long enough to score")
    nll = total / count
    return {"nll": nll, "perplexity": math.exp(min(nll, 50)), "tokens": count,
            "non_finite_logits": overflowed,
            "note": ("logits contained non-finite values and were clamped; the "
                     "perplexity is a lower bound on the damage"
                     if overflowed else "all logits finite")}


@dataclass
class VariantResult:
    variant: str
    supported: bool
    parameter_bytes: int
    compression_vs_fp32: float
    nll: float | None
    perplexity: float | None
    nll_increase_vs_fp32: float | None
    prefill_p50_ms: float | None
    speedup_vs_fp32: float | None
    detail: dict = field(default_factory=dict)
    verdict: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def compare_variants(model, eval_ids: torch.Tensor, *, device: torch.device,
                     variants=VARIANTS, bench_shape=(1, 128), vocab: int = 1024,
                     block_size: int = 64, repeats: int = 10) -> dict:
    """Every variant on the same evaluation tokens and the same timing shape.

    Same data for every variant, because a quality comparison across different
    evaluation sets measures the sets.
    """
    from research.infer.bench import benchmark_prefill

    results, ref = [], None
    for v in variants:
        m, info = make_variant(model, v, device, block_size=block_size)
        supported = "unsupported" not in info
        size = parameter_bytes(m)
        quality = None
        if supported:
            try:
                quality = perplexity(m, eval_ids, device=device)
            except RuntimeError as e:
                info["quality_error"] = str(e)[:160]
        timing = None
        if supported:
            try:
                b, t = bench_shape
                timing = benchmark_prefill(m, batch=b, length=t, vocab=vocab,
                                           device=device, repeats=repeats,
                                           warmup=3)
            except RuntimeError as e:
                info["timing_error"] = str(e)[:160]

        r = VariantResult(
            variant=v, supported=supported, parameter_bytes=size,
            compression_vs_fp32=(ref["parameter_bytes"] / size) if ref else 1.0,
            nll=quality["nll"] if quality else None,
            perplexity=quality["perplexity"] if quality else None,
            nll_increase_vs_fp32=((quality["nll"] - ref["nll"])
                                 if quality and ref and ref["nll"] is not None
                                 else None),
            prefill_p50_ms=(timing["timing"]["p50_ms"] if timing else None),
            speedup_vs_fp32=None, detail=info)

        if ref is None:
            ref = {"parameter_bytes": size, "nll": r.nll,
                   "prefill_p50_ms": r.prefill_p50_ms}
        elif r.prefill_p50_ms and ref["prefill_p50_ms"]:
            r.speedup_vs_fp32 = ref["prefill_p50_ms"] / r.prefill_p50_ms

        # The verdict refuses to trade size against nothing.
        if not supported:
            r.verdict = (f"NOT SUPPORTED on {device.type}: "
                         f"{info.get('unsupported', 'unknown')}")
        elif r.nll is None:
            r.verdict = ("SIZE ONLY: quality was not measured, so the "
                         "compression ratio says nothing about whether this "
                         "variant is usable.")
        elif r.nll_increase_vs_fp32 is None:
            r.verdict = (f"REFERENCE: {size / 2**20:.1f} MiB, nll {r.nll:.4f}. "
                         f"Every other variant is measured against this.")
        elif r.nll_increase_vs_fp32 > 0.1:
            r.verdict = (f"DEGRADED: {r.compression_vs_fp32:.2f}x smaller but "
                         f"nll rises {r.nll_increase_vs_fp32:+.4f} "
                         f"(ppl {ref['nll'] and math.exp(ref['nll']):.1f} -> "
                         f"{r.perplexity:.1f}). The compression is not free.")
        else:
            r.verdict = (f"ACCEPTABLE on this set: {r.compression_vs_fp32:.2f}x "
                         f"smaller, nll {r.nll_increase_vs_fp32:+.4f}"
                         + (f", {r.speedup_vs_fp32:.2f}x prefill speed"
                            if r.speedup_vs_fp32 else "")
                         + f". Measured on {quality['tokens']:,} tokens -- a "
                           f"small set gives a wide interval, and this says "
                           f"nothing about task accuracy.")
        results.append(r.to_dict())

    usable = [r for r in results if r["supported"] and r["nll"] is not None]
    return {
        "device": str(device),
        "on_gpu": device.type == "cuda",
        "eval_tokens": int(eval_ids.numel()),
        "variants": results,
        "summary": (
            "; ".join(f"{r['variant']} {r['compression_vs_fp32']:.2f}x, "
                      f"nll {r['nll_increase_vs_fp32']:+.4f}"
                      if r["nll_increase_vs_fp32"] is not None
                      else f"{r['variant']} reference"
                      for r in usable)
            + (f". Measured on {device.type}"
               + ("" if device.type == "cuda" else
                  " -- CPU timings do not predict GPU behaviour, and fp16/bf16 "
                  "kernels differ entirely between the two")) + "."),
    }
