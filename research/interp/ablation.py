"""Component ablation: does removing a component change the output?

Zero ablation is the obvious implementation and the misleading one. Zero is
not a neutral value in a residual stream -- it is far outside the distribution
the next layer was trained on, so a large effect can mean "this component
matters" or merely "the model has never seen a zero here". Mean ablation
replaces the component's output with its average over the dataset, which keeps
the activation in distribution and asks the narrower question: does the
input-dependent part of this component matter?

Both are reported. Where they disagree, the mean-ablation number is the one
that supports a claim about the component's role, and the gap between them is
itself worth reading: a large zero effect with a small mean effect says the
component's constant contribution carries the weight.

Every ablation also reports the effect of ablating components the hypothesis
does NOT implicate. Without that comparison a measured effect has no scale:
if ablating any layer costs 2 nats, then 2 nats at the layer of interest is
the baseline, not a finding.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F


COMPONENTS = ("attn", "mlp")


def _component(model: nn.Module, layer: int, component: str) -> nn.Module:
    blocks = getattr(model, "blocks", None)
    if blocks is None:
        raise AttributeError("model has no `blocks`")
    if not 0 <= layer < len(blocks):
        raise ValueError(f"layer {layer} out of range (0..{len(blocks) - 1})")
    if component not in COMPONENTS:
        raise ValueError(f"component must be one of {COMPONENTS}, got {component!r}")
    return getattr(blocks[layer], component)


@contextmanager
def _ablated(model, layer: int, component: str, mode: str,
             mean_value: torch.Tensor | None):
    """Replace a component's output for the duration of the block."""
    mod = _component(model, layer, component)

    def hook(_m, _i, out):
        is_tuple = isinstance(out, tuple)
        t = out[0] if is_tuple else out
        if mode == "zero":
            new = torch.zeros_like(t)
        elif mode == "mean":
            if mean_value is None:
                raise ValueError("mean ablation needs a mean_value")
            new = mean_value.to(t.device, t.dtype).expand_as(t).clone()
        else:
            raise ValueError(f"unknown ablation mode {mode!r}")
        return (new,) + tuple(out[1:]) if is_tuple else new

    handle = mod.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _mean_output(model, token_ids, layer: int, component: str,
                 batch_size: int) -> torch.Tensor:
    """Average component output over the dataset, per channel.

    Averaged over batch and position: a per-position mean would not apply to a
    sequence of a different length, and the point is a value that is in
    distribution, not a reconstruction.
    """
    mod = _component(model, layer, component)
    captured: list[torch.Tensor] = []

    def hook(_m, _i, out):
        t = out[0] if isinstance(out, tuple) else out
        captured.append(t.detach().reshape(-1, t.shape[-1]).mean(0).cpu())

    handle = mod.register_forward_hook(hook)
    device = next(model.parameters()).device
    try:
        with torch.no_grad():
            for s in range(0, len(token_ids), batch_size):
                model.logits(token_ids[s:s + batch_size].to(device))
    finally:
        handle.remove()
    return torch.stack(captured).mean(0)


def _mean_loss(model, token_ids, *, batch_size: int) -> float:
    """Next-token cross-entropy, token-weighted.

    Averaging per batch instead of per token would weight a short final batch
    equally with a full one.
    """
    device = next(model.parameters()).device
    total, count = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(token_ids), batch_size):
            batch = token_ids[s:s + batch_size].to(device)
            if batch.shape[1] < 2:
                continue
            logits = model.logits(batch)[:, :-1]
            target = batch[:, 1:]
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                reduction="sum")
            total += loss.item()
            count += target.numel()
    if count == 0:
        raise ValueError("no sequences long enough to score")
    return total / count


@dataclass
class AblationResult:
    layer: int
    component: str
    baseline_loss: float
    zero_ablated_loss: float
    mean_ablated_loss: float
    zero_effect: float
    mean_effect: float
    interpretation: str

    def to_dict(self) -> dict:
        return asdict(self)


def ablate_component(model, token_ids, layer: int, component: str, *,
                     baseline: float | None = None,
                     batch_size: int = 8) -> AblationResult:
    """Measure one component both ways. Effects are in nats per token."""
    was_training = model.training
    model.eval()
    try:
        base = _mean_loss(model, token_ids, batch_size=batch_size) \
            if baseline is None else baseline
        with _ablated(model, layer, component, "zero", None):
            zero = _mean_loss(model, token_ids, batch_size=batch_size)
        mean_val = _mean_output(model, token_ids, layer, component, batch_size)
        with _ablated(model, layer, component, "mean", mean_val):
            mean = _mean_loss(model, token_ids, batch_size=batch_size)
    finally:
        if was_training:
            model.train()

    z_eff, m_eff = zero - base, mean - base
    if m_eff < 0.01 and z_eff > 0.5:
        interp = (f"Zero ablation costs {z_eff:+.3f} nats but mean ablation only "
                  f"{m_eff:+.3f}. The component's CONSTANT contribution matters; "
                  f"its input-dependent part barely does. A claim that this "
                  f"component computes something input-specific is not supported.")
    elif m_eff < 0.01:
        interp = (f"Neither ablation moves the loss ({z_eff:+.3f} zero, "
                  f"{m_eff:+.3f} mean). This component does not matter for these "
                  f"inputs.")
    elif m_eff > 0.1:
        interp = (f"Mean ablation costs {m_eff:+.3f} nats, so the "
                  f"input-dependent part of this component matters. Compare "
                  f"against the other layers before calling it important.")
    else:
        interp = (f"Small input-dependent effect ({m_eff:+.3f} nats). Read it "
                  f"against the sweep, not on its own.")

    return AblationResult(layer=layer, component=component, baseline_loss=base,
                          zero_ablated_loss=zero, mean_ablated_loss=mean,
                          zero_effect=z_eff, mean_effect=m_eff,
                          interpretation=interp)


def ablation_sweep(model, token_ids, *, batch_size: int = 8) -> dict:
    """Every component of every layer, so each effect has a scale."""
    n_layers = len(model.blocks)
    base = _mean_loss(model, token_ids, batch_size=batch_size)
    results = [ablate_component(model, token_ids, i, c, baseline=base,
                                batch_size=batch_size).to_dict()
               for i in range(n_layers) for c in COMPONENTS]

    effects = [r["mean_effect"] for r in results]
    median = sorted(effects)[len(effects) // 2]
    worst = max(results, key=lambda r: r["mean_effect"])
    return {
        "baseline_loss": base,
        "n_layers": n_layers,
        "components": results,
        "median_mean_effect": median,
        "largest_mean_effect": {k: worst[k] for k in ("layer", "component",
                                                      "mean_effect")},
        "summary": (
            f"Mean-ablation effects span {min(effects):+.3f} to "
            f"{max(effects):+.3f} nats, median {median:+.3f}. The largest is "
            f"{worst['component']} in layer {worst['layer']} at "
            f"{worst['mean_effect']:+.3f}. A component is only notable against "
            f"this spread: at this median, an effect under "
            f"{max(2 * abs(median), 0.02):.3f} nats is unremarkable."),
    }
