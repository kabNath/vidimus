"""B4 variants: full fine-tuning, LoRA, and 4-bit-base LoRA (QLoRA).

Two things about this scale, stated before any result is read
--------------------------------------------------------------
**QLoRA is solving a problem this model does not have.** 98.3M parameters in
fp32 are 0.39 GB, and with AdamW's two moments 1.18 GB, against 24 GB of VRAM.
Full fine-tuning fits with ~22 GB to spare. QLoRA exists to fit a model that
would not otherwise fit; here it cannot demonstrate that, and any memory
saving it shows is a saving on something that was never scarce. It is kept as
a measurable comparison, labelled as such.

**LoRA here does not cover the QKV projections.** TinyGPT's attention is
`nn.MultiheadAttention`, whose input projection is a bare `in_proj_weight`
parameter rather than an `nn.Linear` module, so the usual module-swap cannot
reach it. The adapters attach to `attn.out_proj` and both MLP linears. That is
a smaller adapted surface than a standard LoRA setup, which usually includes
q, k and v, and it will understate what LoRA can do. The count of adapted and
skipped modules is reported with every run so the comparison is read with
that in mind, rather than as a verdict on LoRA.

The 4-bit quantiser here is our own NF4 implementation, not bitsandbytes.
Memory figures from it are real -- the weights genuinely occupy 4 bits each.
Timing figures are NOT comparable with bitsandbytes, whose CUDA kernels fuse
dequantisation into the matmul; ours dequantises in PyTorch ops. Every result
carries that distinction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

# NF4 levels: the normal-float quantile grid, symmetric, with an exact zero.
NF4_LEVELS = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
    0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0])


class LoRALinear(nn.Module):
    """y = W0 x + (alpha/r) * B A x, with W0 frozen."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16,
                 dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha = r, alpha
        self.scaling = alpha / r
        # On the base's device and dtype. Creating these on CPU and grafting
        # them into a model already moved to CUDA is the same device mismatch
        # as in equivalent_to, one layer down, and it fires on the first
        # forward pass rather than at construction.
        ref = next(base.parameters(), None)
        if ref is None:
            ref = next(base.buffers(), None)
        dev = ref.device if ref is not None else torch.device("cpu")
        dt = ref.dtype if (ref is not None and ref.is_floating_point()) \
            else torch.float32
        self.lora_A = nn.Parameter(torch.zeros(r, base.in_features,
                                               device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r,
                                               device=dev, dtype=dt))
        # A random, B zero: the adapter starts as an exact no-op, so the
        # model at step 0 is the base model and any change is attributable.
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.base(x) + self.dropout(x) @ self.lora_A.t() @ self.lora_B.t() * self.scaling

    def merged_weight(self) -> torch.Tensor:
        return self.base.weight + (self.lora_B @ self.lora_A) * self.scaling


class NF4Linear(nn.Module):
    """A frozen linear whose weight is stored in 4 bits, blockwise-scaled."""

    def __init__(self, base: nn.Linear, block: int = 64):
        super().__init__()
        w = base.weight.detach().float()
        self.out_features, self.in_features = w.shape
        self.block = block
        flat = w.reshape(-1)
        pad = (-flat.numel()) % block
        if pad:
            # Same device as the weight: torch.zeros defaults to CPU, and
            # concatenating a CPU tensor onto a CUDA one raises.
            flat = torch.cat([flat, torch.zeros(pad, device=flat.device)])
        blocks = flat.reshape(-1, block)
        scale = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        idx = (blocks / scale).unsqueeze(-1).sub(
            NF4_LEVELS.to(blocks.device).view(1, 1, -1)
        ).abs().argmin(-1).to(torch.uint8)
        # Two 4-bit codes per byte: the storage saving is real, not notional.
        packed = (idx[:, 0::2] << 4) | idx[:, 1::2]
        self.register_buffer("packed", packed)
        self.register_buffer("scale", scale)
        self.register_buffer("levels", NF4_LEVELS.to(w.device).clone())
        self.numel = w.numel()
        self.bias = None
        if base.bias is not None:
            self.register_buffer("bias_buf", base.bias.detach().clone())
            self.bias = "bias_buf"

    def dequantise(self) -> torch.Tensor:
        hi = (self.packed >> 4).long()
        lo = (self.packed & 0x0F).long()
        idx = torch.stack([hi, lo], dim=-1).reshape(self.packed.shape[0], -1)
        w = self.levels[idx] * self.scale
        return w.reshape(-1)[: self.numel].reshape(self.out_features,
                                                   self.in_features)

    def forward(self, x):
        w = self.dequantise().to(x.dtype)
        b = getattr(self, self.bias) if self.bias else None
        return torch.nn.functional.linear(x, w, b)

    def storage_bytes(self) -> int:
        return self.packed.numel() + self.scale.numel() * 4


def _targets(model) -> tuple[list[tuple[nn.Module, str, nn.Linear]], list[str]]:
    """nn.Linear modules LoRA can attach to, and what it cannot reach."""
    found, skipped = [], []
    for name, mod in model.named_modules():
        is_mha = isinstance(mod, nn.MultiheadAttention)
        if is_mha:
            # MultiheadAttention reads self.out_proj.weight directly in its
            # forward, so wrapping out_proj raises AttributeError, and
            # in_proj_weight is a bare Parameter no swap can reach. Run
            # make_attention_adaptable() first to adapt attention at all.
            skipped.append(f"{name}: whole attention module not adapted "
                           f"(call make_attention_adaptable first)")
            continue
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                full = f"{name}.{child_name}" if name else child_name
                if full.endswith("head"):
                    skipped.append(f"{full} (tied output head)")
                    continue
                found.append((mod, child_name, child))
    return found, skipped


def apply_lora(model, *, r: int = 8, alpha: int = 16, dropout: float = 0.0,
               quantise_base: bool = False) -> dict:
    """Freeze the model and attach adapters. Returns what was and was not done."""
    for p in model.parameters():
        p.requires_grad_(False)
    targets, skipped = _targets(model)
    adapted, quant_bytes, orig_bytes = [], 0, 0
    for parent, child_name, child in targets:
        base: nn.Module = child
        if quantise_base:
            q = NF4Linear(child)
            orig_bytes += child.weight.numel() * 4
            quant_bytes += q.storage_bytes()
            base = q
        wrapper = LoRALinear(base if isinstance(base, nn.Linear) else child,
                             r=r, alpha=alpha, dropout=dropout)
        if quantise_base:
            # Replace the frozen base with the quantised one inside the wrapper.
            wrapper.base = base
        setattr(parent, child_name, wrapper)
        adapted.append(f"{child_name}:{child.in_features}x{child.out_features}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    info = {
        "method": "qlora" if quantise_base else "lora",
        "rank": r, "alpha": alpha,
        "modules_adapted": len(adapted),
        "modules_skipped": skipped,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_fraction": round(trainable / max(1, total), 6),
        "adapted_surface_caveat": (
            "q/k/v are not adapted: MultiheadAttention keeps in_proj_weight as "
            "a bare Parameter. This is a smaller adapted surface than a "
            "standard LoRA configuration and understates what LoRA can do."),
    }
    if quantise_base:
        info.update({
            "base_weight_bytes_fp32": orig_bytes,
            "base_weight_bytes_nf4": quant_bytes,
            "compression": round(orig_bytes / max(1, quant_bytes), 2),
            "quantiser": "our NF4, not bitsandbytes",
            "timing_caveat": (
                "Memory figures are real. Timing is NOT comparable with "
                "bitsandbytes, which fuses dequantisation into the matmul; "
                "this dequantises in PyTorch ops and will be slower."),
            "scale_caveat": (
                "At 98.3M parameters the full model plus AdamW is 1.18 GB of "
                "24 GB. QLoRA is not solving the problem it was designed for "
                "here; the saving is on memory that was not scarce."),
        })
    return info


def full_finetune_info(model) -> dict:
    for p in model.parameters():
        p.requires_grad_(True)
    total = sum(p.numel() for p in model.parameters())
    return {"method": "full", "trainable_parameters": total,
            "total_parameters": total, "trainable_fraction": 1.0,
            "modules_skipped": [],
            "note": ("Every parameter trains. At this scale the optimiser "
                     "state is 0.79 GB, so this fits comfortably.")}


# ---------------------------------------------------------------------------
# Making attention adaptable without changing the model
# ---------------------------------------------------------------------------
class AdaptableAttention(nn.Module):
    """nn.MultiheadAttention(bias=False) re-expressed as four nn.Linear.

    Why this exists: MultiheadAttention computes its forward from
    `self.out_proj.weight` directly, so swapping out_proj for an adapter
    breaks it, and `in_proj_weight` is a bare Parameter that no module swap
    can reach. LoRA could therefore only attach to the MLPs -- about two
    thirds of the non-embedding parameters -- and a comparison against full
    fine-tuning would be measuring our implementation's reach rather than
    LoRA's.

    This module holds the SAME weights, rearranged into q, k, v and out
    projections that adapters can wrap. It changes no value: `equivalent_to`
    checks that against the original before anything is trained, and the
    phase refuses to proceed if the check fails.
    """

    def __init__(self, mha: nn.MultiheadAttention):
        super().__init__()
        d = mha.embed_dim
        self.embed_dim, self.num_heads = d, mha.num_heads
        self.head_dim = d // mha.num_heads
        w = mha.in_proj_weight.detach()
        # device AND dtype from the source weights. Constructing these on the
        # default device and then copy_()-ing CUDA weights into them succeeds
        # silently -- copy_ crosses devices -- and leaves four CPU Linears
        # inside a CUDA model, which raises at the first matmul and not at
        # construction. dtype matters for the same reason: a float64 pass
        # over the model must not meet float32 projections.
        kw = {"device": w.device, "dtype": w.dtype}
        self.q = nn.Linear(d, d, bias=False, **kw)
        self.k = nn.Linear(d, d, bias=False, **kw)
        self.v = nn.Linear(d, d, bias=False, **kw)
        self.out = nn.Linear(d, d, bias=False, **kw)
        with torch.no_grad():
            self.q.weight.copy_(w[:d])
            self.k.weight.copy_(w[d:2 * d])
            self.v.weight.copy_(w[2 * d:])
            self.out.weight.copy_(mha.out_proj.weight.detach())

    def forward(self, query, key=None, value=None, attn_mask=None,
                need_weights=False):
        x = query
        b, t, _ = x.shape
        def split(p):
            return p(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        a = torch.nn.functional.scaled_dot_product_attention(
            split(self.q), split(self.k), split(self.v), attn_mask=attn_mask)
        a = a.transpose(1, 2).reshape(b, t, self.embed_dim)
        return self.out(a), None


def make_attention_adaptable(model) -> dict:
    """Replace every MultiheadAttention in place. Values must not change."""
    replaced = []
    for name, mod in model.named_modules():
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.MultiheadAttention):
                setattr(mod, child_name, AdaptableAttention(child))
                replaced.append(f"{name}.{child_name}" if name else child_name)
    return {"attention_modules_replaced": len(replaced), "names": replaced}


def same_device(a, b) -> bool:
    """Do these name the same physical device?

    torch.device("cuda") and torch.device("cuda:0") are the same device and
    different strings. Comparing them as strings made the QLoRA smoke check
    fail with nothing misplaced: {"cuda:0"} <= {"cuda"} is False. Every
    device comparison in this package goes through here.
    """
    da, db = torch.device(a), torch.device(b)
    return da.type == db.type and (da.index or 0) == (db.index or 0)


def placement_audit(model, *, expect: torch.device | str | None = None) -> dict:
    """Every parameter and buffer, grouped by device and dtype.

    `_model_device` returns the FIRST parameter's device, which is exactly
    the check that missed four CPU Linears inside a CUDA model: the first
    parameter was the embedding, already on CUDA, and the audit stopped
    there. This one lists all of them and names the offenders.
    """
    by_device: dict[str, list[str]] = {}
    by_dtype: dict[str, int] = {}
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        by_device.setdefault(str(t.device), []).append(name)
        by_dtype[str(t.dtype)] = by_dtype.get(str(t.dtype), 0) + 1
    devices = sorted(by_device)
    target = str(torch.device(expect)) if expect is not None else (
        devices[0] if len(devices) == 1 else None)
    misplaced = [] if target is None else [
        n for dev, names in by_device.items() if not same_device(dev, target)
        for n in names]
    distinct = []
    for d in devices:
        if not any(same_device(d, k) for k in distinct):
            distinct.append(d)
    return {
        "devices": devices,
        "distinct_devices": distinct,
        "consistent": len(distinct) == 1,
        "expected": target,
        "misplaced": misplaced[:20],
        "misplaced_count": len(misplaced),
        "tensors_by_device": {d: len(v) for d, v in by_device.items()},
        "dtypes": by_dtype,
        "ok": len(distinct) == 1 and not misplaced,
    }


def _model_device(model) -> torch.device:
    """The device the model's parameters are on, buffers as a fallback.

    A quantised model may have no floating parameters left on the device --
    NF4Linear keeps its packed weights as buffers -- so parameters alone is
    not a reliable probe.
    """
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def equivalent_to(model_a, model_b, *, vocab: int, context: int,
                  atol: float | None = None, seed: int = 0) -> dict:
    """Do two models produce the same logits on the same tokens?

    DELEGATES to research.adapt.numerics.compare_implementations. This
    function used to carry its own float32 comparison against atol=1e-5, which
    is how the project ended up with TWO divergent numeric checks: B4's
    1.916e-05 failure was fixed by moving to a float64 gate in numerics.py,
    and this one kept the old threshold, so B8's quantisation path failed at
    2.0146e-05 on exactly the same kind of rounding -- a defect already solved,
    re-encountered because the fix lived in one of two copies.

    A float32 difference of 2e-05 between two models that compute the same
    function in a different order is rounding, not divergence. Raising the
    tolerance would hide a real difference of 3e-05 just as effectively; the
    float64 gate distinguishes the two instead of trading one error for the
    other.

    Inputs are built on CPU under a CPU generator and then moved to the
    model's device. Generating on the device would make the probe tokens
    depend on which device ran it, so the same call would compare different
    sequences on CPU and on CUDA; building them once and moving keeps the
    comparison identical everywhere.

    The device is read from the model rather than assumed. The first version
    left the tokens on CPU while the caller had already moved the models to
    CUDA, which raised a device mismatch the moment this ran on the GPU --
    invisible in CPU testing, and it reached the server.

    `atol` is accepted for backwards compatibility and is NOT a pass
    threshold: equivalence is decided in float64. When given, it is recorded
    and the float32 gap is reported against it, so a caller that passed one
    can see what it would have decided.
    """
    from research.adapt.numerics import FLOAT64_GATE, compare_implementations

    report = compare_implementations(model_a, model_b, vocab=vocab,
                                     context=context, seed=seed)
    d = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    out = {
        "max_abs_logit_diff": d.get("float32_max_abs_diff"),
        "float64_rel": d.get("float64_max_rel_diff"),
        "float64_abs": d.get("float64_max_abs_diff"),
        "rounding_envelope": d.get("rounding_envelope"),
        "argmax_agreement": d.get("argmax_agreement"),
        "tolerance": FLOAT64_GATE,
        "tolerance_basis": "float64 relative difference",
        "equivalent": bool(d.get("equivalent")),
        "device": d.get("device"),
        "lengths": [pl.get("length") for pl in d.get("per_length", [])],
        "verdict": d.get("verdict"),
        "detail": d.get("detail"),
        "report": d,
    }
    if atol is not None:
        out["legacy_float32_atol"] = atol
        out["legacy_float32_verdict"] = (
            (out["max_abs_logit_diff"] or 0.0) <= atol)
        out["legacy_note"] = (
            f"atol={atol} was supplied but is not the pass threshold; "
            f"equivalence is decided in float64. The float32 gap "
            f"{out['max_abs_logit_diff']} would have been called "
            f"{'equivalent' if out['legacy_float32_verdict'] else 'DIFFERENT'} "
            f"by the old check.")
    return out
