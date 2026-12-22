"""Standalone CUDA smoke test for the adaptation path.

    python -m research.adapt.cuda_smoke                 # tiny synthetic model
    python -m research.adapt.cuda_smoke --base-run DIR  # the real checkpoint

Runs in seconds, trains nothing, and writes nothing outside --out. Its
purpose is to fail here rather than forty minutes into B4.

Checks, in the order a failure would occur:

  1. placement of EVERY parameter and buffer, not the first one
  2. forward through the original MultiheadAttention
  3. forward through AdaptableAttention
  4. float32 and float64 comparison of the two
  5. placement again after deepcopy and after the float64 round trip
  6. LoRA forward and backward, with the frozen base verified unmoved
  7. QLoRA/NF4 forward and backward, with the packed weights on device

Each check reports what it measured. A pass here does not mean B4 will
succeed; it means the device and numerics path is sound, which is a
different and smaller claim.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

from research.adapt.lora import (AdaptableAttention, NF4Linear, apply_lora,
                                 make_attention_adaptable, placement_audit,
                                 same_device)
from research.adapt.numerics import compare_implementations


def _result(name: str, ok: bool, detail: str, measured: dict | None = None,
            criteria: dict | None = None):
    """A check, with every sub-criterion named.

    A check that reports only a boolean forces the reader to re-derive which
    condition failed. QLoRA reported FAIL while compression, gradients and
    device placement all looked right in the same line, because the failing
    condition was a string comparison nobody could see.
    """
    return {"check": name, "passed": bool(ok), "detail": detail,
            "criteria": criteria or {}, "measured": measured or {}}


def _crit(**kv) -> dict:
    """Sub-criteria as {name: {"passed": bool, "detail": str}}."""
    return {k: {"passed": bool(v[0]), "detail": v[1]} for k, v in kv.items()}


def _build_tiny(device, vocab=256, layers=2, d=128, heads=4, ctx=64):
    import importlib.util
    bench = Path(__file__).resolve().parents[1] / "benchmark" / "gpu_smoke_test.py"
    spec = importlib.util.spec_from_file_location("gpu_smoke_test", bench)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    preset = mod.Preset(n_layer=layers, n_head=heads, n_embd=d,
                        block_size=ctx, vocab_size=vocab)
    return mod.TinyGPT(preset).to(device).eval(), preset


def _load_real(base_run: Path, device):
    from research.adapt.pipeline import load_base
    model, preset, cfg, _ = load_base(base_run, device)
    return model.eval(), preset


def run(device: torch.device, *, base_run: Path | None = None) -> dict:
    checks: list[dict] = []

    if base_run:
        model, preset = _load_real(base_run, device)
        source = f"real checkpoint from {base_run}"
    else:
        model, preset = _build_tiny(device)
        source = "synthetic tiny model"
    vocab, ctx = preset.vocab_size, preset.block_size
    probe_len = min(32, ctx)
    x = torch.randint(0, vocab, (2, probe_len), device=device)

    # 1. placement of everything
    a = placement_audit(model, expect=device)
    checks.append(_result(
        "placement_base", a["ok"],
        f"{sum(a['tensors_by_device'].values())} tensors on {a['devices']}"
        + ("" if a["ok"] else f"; misplaced: {a['misplaced'][:5]}"), a))

    # 2. original attention forward
    try:
        with torch.no_grad():
            out0 = model.logits(x)
        checks.append(_result("forward_original", True,
                              f"logits {tuple(out0.shape)} on {out0.device}"))
    except Exception as e:                                   # noqa: BLE001
        checks.append(_result("forward_original", False,
                              f"{type(e).__name__}: {e}"))
        return _summary(checks, source, device)

    # 3-5. adaptable attention
    ref = copy.deepcopy(model)
    rep = make_attention_adaptable(model)
    a2 = placement_audit(model, expect=device)
    checks.append(_result(
        "placement_after_replacement", a2["ok"],
        f"replaced {rep['attention_modules_replaced']} attention modules; "
        f"devices {a2['devices']}"
        + ("" if a2["ok"] else
           f". THIS IS THE REPORTED BUG: {a2['misplaced_count']} tensors on "
           f"the wrong device, e.g. {a2['misplaced'][:4]}"), a2))
    try:
        with torch.no_grad():
            out1 = model.logits(x)
        checks.append(_result("forward_adaptable", True,
                              f"logits {tuple(out1.shape)} on {out1.device}"))
    except Exception as e:                                   # noqa: BLE001
        checks.append(_result("forward_adaptable", False,
                              f"{type(e).__name__}: {e}"))
        return _summary(checks, source, device)

    try:
        eq = compare_implementations(ref, model, vocab=vocab,
                                     context=probe_len,
                                     label_a="original", label_b="adaptable")
        checks.append(_result(
            "numeric_equivalence", eq.equivalent,
            f"{eq.verdict}; float64 {eq.float64_max_rel_diff:.3e} rel, "
            f"float32 {eq.float32_max_abs_diff:.3e} abs, argmax "
            f"{eq.argmax_agreement:.4f}, NLL gap {eq.nll_difference:.3e}",
            eq.to_dict()))
    except Exception as e:                                   # noqa: BLE001
        checks.append(_result("numeric_equivalence", False,
                              f"{type(e).__name__}: {e}"))

    a3 = placement_audit(model, expect=device)
    checks.append(_result(
        "placement_after_float64_roundtrip", a3["ok"],
        f"devices {a3['devices']}, dtypes {a3['dtypes']}"
        + ("" if a3["ok"] else f"; misplaced {a3['misplaced'][:4]}"), a3))

    # 6. LoRA forward + backward
    try:
        lm = copy.deepcopy(model)
        info = apply_lora(lm, r=4, alpha=8)
        al = placement_audit(lm, expect=device)
        frozen_before = {n: p.detach().clone()
                         for n, p in lm.named_parameters() if not p.requires_grad}
        opt = torch.optim.AdamW([p for p in lm.parameters() if p.requires_grad],
                                lr=1e-3)
        lm.train()
        lm.logits(x).square().mean().backward()
        grads = sum(1 for p in lm.parameters()
                    if p.requires_grad and p.grad is not None
                    and torch.isfinite(p.grad).all())
        n_train = sum(1 for p in lm.parameters() if p.requires_grad)
        opt.step()
        thawed = [n for n, p in lm.named_parameters()
                  if n in frozen_before
                  and not torch.equal(p.detach(), frozen_before[n])]
        crit = _crit(
            placement=(al["ok"], f"all tensors on {al['distinct_devices']}"),
            gradients=(grads == n_train,
                       f"{grads}/{n_train} finite gradients"),
            freeze_holds=(not thawed,
                          f"{len(thawed)} frozen tensors moved"),
        )
        ok = all(c["passed"] for c in crit.values())
        checks.append(_result(
            "lora_forward_backward", ok,
            f"{info['trainable_parameters']:,} trainable "
            f"({info['trainable_fraction']:.2%}), {grads}/{n_train} finite "
            f"gradients, {len(thawed)} frozen tensors moved, devices "
            f"{al['devices']}",
            {"placement": al, "trainable": info["trainable_parameters"],
             "frozen_that_moved": thawed[:5]}, crit))
    except Exception as e:                                   # noqa: BLE001
        checks.append(_result("lora_forward_backward", False,
                              f"{type(e).__name__}: {e}"))

    # 7. QLoRA / NF4
    try:
        qm = copy.deepcopy(model)
        qinfo = apply_lora(qm, r=4, alpha=8, quantise_base=True)
        aq = placement_audit(qm, expect=device)
        qm.train()
        loss = qm.logits(x).square().mean()
        loss.backward()
        gq = sum(1 for p in qm.parameters()
                 if p.requires_grad and p.grad is not None
                 and torch.isfinite(p.grad).all())
        nq = sum(1 for p in qm.parameters() if p.requires_grad)
        packed = [(n, b.device) for n, b in qm.named_buffers()
                  if n.endswith("packed")]
        # Device-aware, not string equality: cuda and cuda:0 are one device.
        packed_ok = all(same_device(d, device) for _, d in packed)
        crit = _crit(
            placement=(aq["ok"],
                       f"all tensors on {aq['distinct_devices']}"
                       + ("" if aq["ok"] else
                          f"; misplaced {aq['misplaced'][:4]}")),
            gradients=(gq == nq,
                       f"{gq}/{nq} trainable tensors have finite gradients"),
            packed_on_device=(packed_ok,
                              f"{len(packed)} packed buffers on "
                              f"{sorted({str(d) for _, d in packed}) or 'n/a'}, "
                              f"target {device}"),
            compression=(bool(qinfo.get("compression", 0) > 4),
                         f"{qinfo.get('compression')}x vs fp32"),
        )
        ok = all(c["passed"] for c in crit.values())
        failing = [k for k, c in crit.items() if not c["passed"]]
        checks.append(_result(
            "qlora_forward_backward", ok,
            f"compression {qinfo.get('compression')}x, {gq}/{nq} finite "
            f"gradients, packed on "
            f"{sorted({str(d) for _, d in packed}) or 'n/a'}"
            + ("" if ok else f"  FAILING SUB-CRITERIA: {failing}"),
            {"placement": aq, "compression": qinfo.get("compression"),
             "packed_devices": sorted({str(d) for _, d in packed})},
            crit))
    except Exception as e:                                   # noqa: BLE001
        checks.append(_result("qlora_forward_backward", False,
                              f"{type(e).__name__}: {e}"))

    return _summary(checks, source, device)


# Which checks each B4 variant actually depends on. A QLoRA failure must not
# stop full fine-tuning or LoRA: they are independent experimental arms, and
# blocking them would lose two results to an unrelated defect.
VARIANT_REQUIREMENTS = {
    "full": ["placement_base", "forward_original"],
    "lora": ["placement_base", "forward_original",
             "placement_after_replacement", "forward_adaptable",
             "numeric_equivalence", "lora_forward_backward"],
    "qlora": ["placement_base", "forward_original",
              "placement_after_replacement", "forward_adaptable",
              "numeric_equivalence", "qlora_forward_backward"],
}


def _summary(checks: list[dict], source: str, device) -> dict:
    failed = [c["check"] for c in checks if not c["passed"]]
    by_name = {c["check"]: c for c in checks}
    variants = {}
    for variant, needed in VARIANT_REQUIREMENTS.items():
        blocking = [n for n in needed
                    if n in by_name and not by_name[n]["passed"]]
        variants[variant] = {
            "runnable": not blocking,
            "blocked_by": blocking,
            "requires": needed,
        }
    return {
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "gpu": (torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else None),
        "torch": torch.__version__,
        "source": source,
        "checks": checks,
        "variants": variants,
        "runnable_variants": [v for v, s in variants.items() if s["runnable"]],
        "passed": not failed,
        "failed": failed,
        "verdict": ("the device and numerics path is sound. This does NOT "
                    "predict that B4 will produce a useful model; it means "
                    "the run will not die on placement or on an equivalence "
                    "threshold."
                    if not failed else
                    f"{len(failed)} check(s) failed: {failed}. Variants whose "
                    f"requirements are met can still run -- see `variants` -- "
                    f"so an unrelated defect does not cost the independent "
                    f"arms their results."),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-run", default=None,
                    help="use the real checkpoint instead of a tiny model")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device(args.device or
                       ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cpu":
        print("NOTE: running on CPU. The reported failure was CUDA-only, so a "
              "pass here does not clear it.\n")
    out = run(dev, base_run=Path(args.base_run) if args.base_run else None)
    for c in out["checks"]:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']:34s} "
              f"{c['detail']}")
        for name, sub in c.get("criteria", {}).items():
            print(f"        {'ok  ' if sub['passed'] else 'FAIL'} {name:20s} "
                  f"{sub['detail']}")
    print("\n  variants:")
    for v, st in out["variants"].items():
        print(f"    {v:6s} {'runnable' if st['runnable'] else 'BLOCKED by ' + str(st['blocked_by'])}")
    print(f"\n{out['verdict']}")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2, default=str))
        print(f"\nwritten to {args.out}")
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
