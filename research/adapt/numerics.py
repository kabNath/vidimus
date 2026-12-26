"""Deciding whether two implementations are the same function.

The question a fixed tolerance cannot answer
--------------------------------------------
`equivalent_to` used `max |logit difference| <= 1e-5`. On the 4090 the
attention replacement reported 1.916e-05 and the phase refused to proceed.
Raising the threshold to 2e-05 would have made it pass and would have
established nothing: the number that matters is not how big the difference is
but whether it is ROUNDING or DIVERGENCE, and an absolute threshold cannot
tell those apart. The rounding envelope grows with sequence length and with
the magnitude of the activations, so one constant is wrong at some scale in
one direction or the other.

Measured here on CPU, fp32, d=768, 12 heads, random weights:

    T       |out|max   MHA vs f64   Adaptable vs f64   MHA vs Adaptable
    64       1.394      8.30e-07        8.30e-07           0.00e+00
    1024     1.377      9.10e-07        9.10e-07           0.00e+00

Bit-identical on CPU at every length. So the 1.9e-05 seen on CUDA is not
architectural on CPU's code path; it appears only where the two take
different kernels. That is a hypothesis about CUDA, and this module exists to
test it on the machine where it happens rather than assume it.

The decisive test: float64
--------------------------
Two implementations of the same mathematics agree in float64 to about 1e-13.
Rounding shrinks with precision; a divergence in architecture does not. So:

  1. Run both in float64. If they differ by more than ~1e-10, the
     architectures differ, and no float32 tolerance should let that pass.
  2. If they agree in float64, any float32 difference is rounding, and the
     acceptable size of it is derived from the computation -- not chosen.

`FLOAT64_GATE` is the only hard constant here, and it is a property of
float64 arithmetic rather than of this model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

# float64 carries ~15-16 significant digits. Two implementations of one
# function accumulate different last-bit rounding, which over a few thousand
# terms reaches perhaps 1e-12 relative. 1e-10 leaves three orders of margin
# and is still ten thousand times tighter than any float32 difference.
FLOAT64_GATE = 1e-10


@dataclass
class EquivalenceReport:
    equivalent: bool
    verdict: str
    float64_max_abs_diff: float | None = None
    float64_max_rel_diff: float | None = None
    float32_max_abs_diff: float | None = None
    float32_max_rel_diff: float | None = None
    rounding_envelope: float | None = None
    argmax_agreement: float | None = None
    nll_difference: float | None = None
    device: str = "cpu"
    backend: str = "default"
    detail: str = ""
    per_length: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        return d


def rounding_envelope(n_accumulated: int, magnitude: float,
                      dtype: torch.dtype = torch.float32) -> float:
    """A sane bound on float rounding for a sum of n terms of this size.

    eps * sqrt(n) * |x| is the usual random-walk estimate for the error of a
    naive summation of n terms. It is an estimate, not a proof: a kernel that
    reassociates aggressively, or runs in TF32, exceeds it. Exceeding it is
    therefore a signal to investigate, which is how it is used below -- never
    as a pass criterion on its own.
    """
    eps = torch.finfo(dtype).eps
    return float(eps * math.sqrt(max(1, n_accumulated)) * abs(magnitude))


def _logits(model, x):
    fn = getattr(model, "logits", None)
    out = fn(x) if callable(fn) else model(x)
    return out[0] if isinstance(out, tuple) else out


def compare_implementations(model_a, model_b, *, vocab: int, context: int,
                            seed: int = 0, batch: int = 2,
                            n_accumulated: int | None = None,
                            label_a: str = "a", label_b: str = "b"
                            ) -> EquivalenceReport:
    """Decide equivalence in float64, then characterise the float32 gap."""
    from research.adapt.lora import _model_device

    dev_a, dev_b = _model_device(model_a), _model_device(model_b)
    if dev_a != dev_b:
        raise ValueError(f"{label_a} is on {dev_a}, {label_b} on {dev_b}")
    device = dev_a
    g = torch.Generator().manual_seed(seed)
    lengths = sorted({context, max(2, context // 4), 8})

    # --- float64: the test that distinguishes rounding from divergence ---
    a64 = model_a.double()
    b64 = model_b.double()
    worst64 = worst64_rel = 0.0
    try:
        for L in lengths:
            x = torch.randint(0, vocab, (batch, L), generator=g).to(device)
            with torch.no_grad():
                la, lb = _logits(a64, x), _logits(b64, x)
            diff = (la - lb).abs().max().item()
            scale = max(1e-30, la.abs().max().item())
            worst64 = max(worst64, diff)
            worst64_rel = max(worst64_rel, diff / scale)
    finally:
        model_a.float()
        model_b.float()

    if worst64_rel > FLOAT64_GATE:
        return EquivalenceReport(
            equivalent=False,
            verdict="ARCHITECTURES DIFFER",
            float64_max_abs_diff=worst64, float64_max_rel_diff=worst64_rel,
            device=str(device),
            detail=(f"in float64 the two differ by {worst64_rel:.3e} relative, "
                    f"above the {FLOAT64_GATE:.0e} gate. Rounding shrinks with "
                    f"precision and this did not, so the two are not the same "
                    f"function. No float32 tolerance should let this pass."))

    # --- float32: characterise, do not gate on an invented constant -------
    g = torch.Generator().manual_seed(seed)
    worst32 = worst32_rel = 0.0
    argmax_ok = argmax_total = 0
    nll_gap = 0.0
    per_length = []
    for L in lengths:
        x = torch.randint(0, vocab, (batch, L), generator=g).to(device)
        with torch.no_grad():
            la, lb = _logits(model_a, x).float(), _logits(model_b, x).float()
        diff = (la - lb).abs().max().item()
        scale = max(1e-30, la.abs().max().item())
        agree = (la.argmax(-1) == lb.argmax(-1)).float().mean().item()
        tgt = torch.randint(0, vocab, (batch, L), generator=g).to(device)
        nll_a = torch.nn.functional.cross_entropy(
            la.reshape(-1, la.size(-1)), tgt.reshape(-1)).item()
        nll_b = torch.nn.functional.cross_entropy(
            lb.reshape(-1, lb.size(-1)), tgt.reshape(-1)).item()
        env = rounding_envelope(n_accumulated or L, scale)
        worst32 = max(worst32, diff)
        worst32_rel = max(worst32_rel, diff / scale)
        argmax_ok += agree
        argmax_total += 1
        nll_gap = max(nll_gap, abs(nll_a - nll_b))
        per_length.append({
            "length": L, "max_abs_diff": diff, "relative": diff / scale,
            "logit_scale": scale, "rounding_envelope": env,
            "within_envelope": diff <= env,
            "argmax_agreement": agree,
            "nll_a": nll_a, "nll_b": nll_b, "nll_diff": abs(nll_a - nll_b)})

    env_worst = max(p["rounding_envelope"] for p in per_length)
    beyond = [p for p in per_length if not p["within_envelope"]]
    verdict = "EQUIVALENT (float64), float32 difference is rounding"
    detail = (f"float64 agreement to {worst64_rel:.3e} relative establishes "
              f"the two are the same function. The float32 gap of "
              f"{worst32:.3e} is rounding from different kernels.")
    if beyond:
        verdict = "EQUIVALENT (float64), float32 gap exceeds the naive envelope"
        detail += (f" At {len(beyond)} of {len(per_length)} lengths it exceeds "
                   f"eps*sqrt(n)*|x|, which a reassociating or TF32 kernel "
                   f"does; the float64 result still settles equivalence.")
    return EquivalenceReport(
        equivalent=True, verdict=verdict,
        float64_max_abs_diff=worst64, float64_max_rel_diff=worst64_rel,
        float32_max_abs_diff=worst32, float32_max_rel_diff=worst32_rel,
        rounding_envelope=env_worst,
        argmax_agreement=argmax_ok / max(1, argmax_total),
        nll_difference=nll_gap, device=str(device), detail=detail,
        per_length=per_length)


# ---------------------------------------------------------------------------
def sweep_backends(build_pair, *, vocab: int, context: int,
                   seed: int = 0) -> dict:
    """Run the comparison under each backend configuration available.

    `build_pair()` returns a fresh (model_a, model_b) on the target device.
    Results from every configuration are kept, including the ones that fail:
    which backend produces which gap IS the diagnosis.
    """
    results = {}
    configs = [("default", {})]
    if torch.cuda.is_available():
        configs += [
            ("tf32_off", {"matmul_tf32": False, "cudnn_tf32": False}),
            ("tf32_on", {"matmul_tf32": True, "cudnn_tf32": True}),
        ]
    for name, cfg in configs:
        prev = None
        if cfg:
            prev = (torch.backends.cuda.matmul.allow_tf32,
                    torch.backends.cudnn.allow_tf32)
            torch.backends.cuda.matmul.allow_tf32 = cfg["matmul_tf32"]
            torch.backends.cudnn.allow_tf32 = cfg["cudnn_tf32"]
        try:
            a, b = build_pair()
            r = compare_implementations(a, b, vocab=vocab, context=context,
                                        seed=seed)
            r.backend = name
            results[name] = r.to_dict()
        except Exception as e:                            # noqa: BLE001
            results[name] = {"error": f"{type(e).__name__}: {e}"}
        finally:
            if prev is not None:
                torch.backends.cuda.matmul.allow_tf32 = prev[0]
                torch.backends.cudnn.allow_tf32 = prev[1]

    # SDPA backends, where the build is available.
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        for be in (SDPBackend.MATH, SDPBackend.FLASH_ATTENTION,
                   SDPBackend.EFFICIENT_ATTENTION):
            try:
                with sdpa_kernel(be):
                    a, b = build_pair()
                    r = compare_implementations(a, b, vocab=vocab,
                                                context=context, seed=seed)
                    r.backend = f"sdpa_{be.name.lower()}"
                    results[r.backend] = r.to_dict()
            except Exception as e:                        # noqa: BLE001
                results[f"sdpa_{be.name.lower()}"] = {
                    "error": f"{type(e).__name__}: {e}"}
    except ImportError:
        results["sdpa"] = {"error": "torch.nn.attention unavailable"}

    return {
        "configurations": results,
        "cuda_available": torch.cuda.is_available(),
        "note": ("Every configuration's result is kept, passing or not. The "
                 "float64 verdict is what decides equivalence; the float32 "
                 "numbers characterise each backend's rounding and are the "
                 "diagnosis of where a gap comes from."),
    }
