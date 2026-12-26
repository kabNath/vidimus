"""Activation patching: is a component causally carrying the information?

The method: run the model on a clean input and on a corrupted one that differs
in the detail of interest. Then run the corrupted input again, but overwrite
one activation with the value it took in the clean run. If the metric recovers,
that activation carried the information.

The metric is normalised recovery:

    (patched - corrupt) / (clean - corrupt)

0.0 means the patch changed nothing; 1.0 means it fully restored the clean
behaviour. The denominator is the whole reason to insist that the corruption
actually moves the metric: when clean and corrupt barely differ, the ratio
divides by noise and produces large numbers that mean nothing. `patch_residual`
refuses to report a recovery when the denominator is too small to divide by.

The control is patching where the hypothesis says nothing should happen -- a
layer or position the account does not implicate. A recovery of 0.9 at the
hypothesised site is only evidence if the control sites sit near 0. Patching
every site and finding uniformly high recovery means the metric is easy to
move, not that every site carries the information.

Scope: this measures one activation at a time against one pair of inputs. It
does not establish a circuit, it does not generalise beyond the pairs tested,
and a site that matters only in combination with another will show nothing
here.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from contextlib import contextmanager

import torch
import torch.nn as nn


MIN_DENOMINATOR = 0.1  # nats of logit difference


def _blocks(model) -> nn.ModuleList:
    blocks = getattr(model, "blocks", None)
    if blocks is None:
        raise AttributeError("model has no `blocks`")
    return blocks


@contextmanager
def _patched(model, layer: int, clean_act: torch.Tensor,
             positions: list[int] | None):
    """Overwrite a block's output with the clean run's value.

    A block's output is the residual stream after that block, so patching here
    replaces everything the layer contributed and everything upstream of it --
    this is residual-stream patching, not component patching. A recovery
    therefore localises information to "at or before this layer", which is
    weaker than localising it to the layer itself.
    """
    blk = _blocks(model)[layer]

    def hook(_m, _i, out):
        is_tuple = isinstance(out, tuple)
        t = out[0] if is_tuple else out
        new = t.clone()
        if positions is None:
            new = clean_act.to(t.device, t.dtype).clone()
        else:
            src = clean_act.to(t.device, t.dtype)
            for p in positions:
                new[:, p, :] = src[:, p, :]
        return (new,) + tuple(out[1:]) if is_tuple else new

    handle = blk.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _capture_block_output(model, token_ids, layer: int) -> torch.Tensor:
    blk = _blocks(model)[layer]
    got: list[torch.Tensor] = []

    def hook(_m, _i, out):
        got.append((out[0] if isinstance(out, tuple) else out).detach())

    handle = blk.register_forward_hook(hook)
    try:
        with torch.no_grad():
            model.logits(token_ids)
    finally:
        handle.remove()
    return got[0]


def _logit_difference(model, token_ids, answer: int, wrong: int) -> float:
    """logit(answer) - logit(wrong) at the final position.

    A difference rather than a probability: it is linear in the logits, so a
    patch's contribution is additive and comparable across sites, which a
    softmax would not be.
    """
    with torch.no_grad():
        logits = model.logits(token_ids)[:, -1, :]
    return (logits[:, answer] - logits[:, wrong]).mean().item()


@dataclass
class PatchResult:
    layer: int
    positions: list[int] | None
    clean_metric: float
    corrupt_metric: float
    patched_metric: float
    denominator: float
    recovery: float | None
    note: str

    def to_dict(self) -> dict:
        return asdict(self)


def patch_residual(model, clean_ids, corrupt_ids, *, layer: int,
                   answer_token: int, wrong_token: int,
                   positions: list[int] | None = None) -> PatchResult:
    """Patch one layer's residual stream from the clean run into the corrupt run."""
    if clean_ids.shape != corrupt_ids.shape:
        raise ValueError(
            f"clean {tuple(clean_ids.shape)} and corrupt "
            f"{tuple(corrupt_ids.shape)} must have the same shape: patching "
            f"copies activations position by position.")
    if answer_token == wrong_token:
        raise ValueError("answer and wrong token must differ")
    if positions is not None:
        t = clean_ids.shape[1]
        bad = [p for p in positions if not -t <= p < t]
        if bad:
            raise ValueError(f"positions out of range for length {t}: {bad}")

    device = next(model.parameters()).device
    clean_ids, corrupt_ids = clean_ids.to(device), corrupt_ids.to(device)
    was_training = model.training
    model.eval()
    try:
        clean = _logit_difference(model, clean_ids, answer_token, wrong_token)
        corrupt = _logit_difference(model, corrupt_ids, answer_token, wrong_token)
        clean_act = _capture_block_output(model, clean_ids, layer)
        with _patched(model, layer, clean_act, positions):
            patched = _logit_difference(model, corrupt_ids, answer_token,
                                        wrong_token)
    finally:
        if was_training:
            model.train()

    denom = clean - corrupt
    if abs(denom) < MIN_DENOMINATOR:
        return PatchResult(
            layer=layer, positions=positions, clean_metric=clean,
            corrupt_metric=corrupt, patched_metric=patched, denominator=denom,
            recovery=None,
            note=(f"NO RECOVERY REPORTED: the corruption moves the metric by "
                  f"only {denom:+.4f} nats, below the {MIN_DENOMINATOR} floor. "
                  f"Dividing by this would turn noise into a large recovery. "
                  f"Use a corruption that actually changes the prediction."))

    recovery = (patched - corrupt) / denom
    if recovery > 0.8:
        note = (f"Patching layer {layer} recovers {recovery:.2f} of the clean "
                f"behaviour. Check the control sites before concluding anything: "
                f"this is residual-stream patching, so the information is at or "
                f"BEFORE this layer, not necessarily in it.")
    elif recovery < 0.1:
        note = (f"Patching layer {layer} recovers {recovery:.2f}: this site does "
                f"not carry the information for this input pair.")
    else:
        note = (f"Partial recovery ({recovery:.2f}) -- the information is "
                f"distributed, or this layer carries part of it.")

    return PatchResult(layer=layer, positions=positions, clean_metric=clean,
                       corrupt_metric=corrupt, patched_metric=patched,
                       denominator=denom, recovery=recovery, note=note)


def patching_sweep(model, clean_ids, corrupt_ids, *, answer_token: int,
                   wrong_token: int, positions: list[int] | None = None) -> dict:
    """Patch every layer, so a recovery has control sites to be read against."""
    n = len(_blocks(model))
    results = [patch_residual(model, clean_ids, corrupt_ids, layer=i,
                              answer_token=answer_token,
                              wrong_token=wrong_token,
                              positions=positions).to_dict()
               for i in range(n)]

    scored = [r for r in results if r["recovery"] is not None]
    if not scored:
        return {"layers": results, "localised": False,
                "summary": ("No layer could be scored: the corruption does not "
                            "move the metric enough to divide by. The experiment "
                            "has not run -- pick a corruption that changes the "
                            "prediction.")}

    recoveries = [r["recovery"] for r in scored]
    best = max(scored, key=lambda r: r["recovery"])
    high = [r["layer"] for r in scored if r["recovery"] > 0.8]
    spread = max(recoveries) - min(recoveries)

    if len(high) == len(scored):
        summary = (f"EVERY layer recovers above 0.8. That is not localisation: "
                   f"the metric is easy to restore from anywhere, so patching "
                   f"distinguishes nothing here. A harder corruption or a "
                   f"narrower metric is needed.")
        localised = False
    elif spread < 0.2:
        summary = (f"Recoveries span only {spread:.2f} ({min(recoveries):.2f} to "
                   f"{max(recoveries):.2f}). No site stands out from the control "
                   f"sites, so nothing is localised.")
        localised = False
    else:
        summary = (f"Recovery peaks at layer {best['layer']} "
                   f"({best['recovery']:.2f}) against a spread of {spread:.2f} "
                   f"across layers. Information is at or before that layer for "
                   f"this input pair -- one pair, one metric, no circuit claim.")
        localised = True

    return {"layers": results, "n_layers": n, "scored": len(scored),
            "peak_layer": best["layer"], "peak_recovery": best["recovery"],
            "recovery_spread": spread, "localised": localised,
            "summary": summary}
