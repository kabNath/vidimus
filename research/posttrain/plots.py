"""Post-training stage 5: training-diagnostic figures from metrics.jsonl.

Plain matplotlib, no helper library: these run on the training server, where a
plugin's figure helpers are not installed, so the style rules are applied
directly here.

One figure, six panels, page width (183 mm / 7.2 in), smallest type 7 pt. Open
frame, sentence titles in regular weight, no legend boxes, series labelled at
the end of their line rather than in a key. Panels in reading order: the two
losses first because they carry the result, then perplexity, then the three
diagnostics that explain the shape of the curves.

What the panels can and cannot show
-----------------------------------
One run. No seed variance was measured, so nothing here has an interval and a
difference smaller than unmeasured run-to-run variation cannot be read as real
-- including the final uptick in validation loss, which may be noise or the
onset of overfitting and cannot be told apart from a single run. The figure
states the unit of replication in its own caption text rather than leaving a
reader to assume replicates exist.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

# Style constants. Three sizes only: base, one step down, one further.
BASE_PT, MID_PT, SMALL_PT = 9, 8, 7
FOCAL = "#1f4e79"        # the focal series
MUTED = "#8c8c8c"        # comparators, context
ALARM = "#b2182b"        # reserved for flagged points only
META_GREY = "#6b6b6b"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 400, "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "font.size": BASE_PT,
        "axes.titlesize": BASE_PT, "axes.labelsize": BASE_PT,
        "legend.fontsize": MID_PT,
        "xtick.labelsize": SMALL_PT, "ytick.labelsize": SMALL_PT,
        "axes.titleweight": "normal", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False,
        "axes.grid": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return plt


def load_metrics(path: Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue           # a run killed mid-write leaves a partial line
    return rows


def _panel_letter(ax, letter: str):
    ax.text(-0.17, 1.04, letter, transform=ax.transAxes,
            fontsize=BASE_PT + 1, fontweight="bold", va="bottom", ha="left")


def _thousands(v, _pos):
    if v >= 1e9:
        return f"{v/1e9:.1f}B"
    if v >= 1e6:
        return f"{v/1e6:.0f}M"
    if v >= 1e3:
        return f"{v/1e3:.0f}k"
    return f"{v:.0f}"


def training_figure(metrics: list[dict], out_path: Path, *,
                    plan: dict | None = None) -> dict:
    """Six diagnostic panels from one run's metrics log."""
    plt = _style()
    from matplotlib.ticker import FuncFormatter

    steps = [r["step"] for r in metrics]
    train = [r["train_loss"] for r in metrics]
    lrs = [r.get("lr") for r in metrics]
    gnorm = [r.get("grad_norm") for r in metrics]
    toks = [r.get("tokens_seen") for r in metrics]
    ev = [r for r in metrics if "val_loss" in r]
    ev_steps = [r["step"] for r in ev]
    ev_loss = [r["val_loss"] for r in ev]
    ev_ppl = [r.get("val_perplexity", math.exp(min(r["val_loss"], 20)))
              for r in ev]

    best_i = min(range(len(ev_loss)), key=lambda i: ev_loss[i]) if ev_loss else None

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4))
    (a, b, c), (d, e, f) = axes

    # (a) training loss
    a.plot(steps, train, lw=0.9, color=FOCAL)
    a.set_title("Training loss falls to " + f"{train[-1]:.2f}" if train else
                "Training loss")
    a.set_xlabel("step"); a.set_ylabel("cross-entropy (nats)")
    if plan and plan.get("vocab"):
        lnv = math.log(plan["vocab"])
        a.axhline(lnv, color=MUTED, lw=0.7, ls="--")
        # Axes coordinates, inset from the right spine: at data coordinates
        # the label sat past the last step and the tight bounding box pushed
        # it outside the panel.
        a.text(0.97, lnv, " ln(V)", transform=a.get_yaxis_transform(),
               fontsize=SMALL_PT, color=META_GREY, va="bottom", ha="right")
    a.margins(0.04)

    # (b) validation loss, with the best point marked
    if ev_steps:
        b.plot(ev_steps, ev_loss, lw=0.9, color=FOCAL, marker="o", ms=2.2)
        if best_i is not None:
            b.plot([ev_steps[best_i]], [ev_loss[best_i]], marker="o", ms=4,
                   mfc="none", mec=ALARM, mew=0.9)
            # Offset away from whichever edge the best point sits near, so
            # the label stays inside the panel.
            near_end = best_i > len(ev_steps) * 0.6
            b.annotate(f"best {ev_loss[best_i]:.3f}",
                       (ev_steps[best_i], ev_loss[best_i]),
                       textcoords="offset points",
                       xytext=(-6, 8) if near_end else (6, 8),
                       ha="right" if near_end else "left",
                       fontsize=SMALL_PT, color=META_GREY)
        b.set_title("Validation loss, best marked")
    else:
        b.set_title("Validation loss (none logged)")
    b.set_xlabel("step"); b.set_ylabel("cross-entropy (nats)")
    b.margins(0.04)

    # (c) perplexity
    if ev_steps:
        c.plot(ev_steps, ev_ppl, lw=0.9, color=FOCAL, marker="o", ms=2.2)
        c.set_title(f"Validation perplexity ends at {ev_ppl[-1]:.1f}")
        c.set_yscale("log")
        c.yaxis.set_major_formatter(FuncFormatter(_thousands))
    else:
        c.set_title("Validation perplexity (none logged)")
    c.set_xlabel("step"); c.set_ylabel("perplexity (log scale)")
    c.margins(0.04)

    # (d) learning rate
    if any(v is not None for v in lrs):
        d.plot(steps, lrs, lw=0.9, color=MUTED)
        peak = max(v for v in lrs if v is not None)
        d.set_title(f"Learning rate, peak {peak:.1e}")
    d.set_xlabel("step"); d.set_ylabel("learning rate")
    d.margins(0.04)

    # (e) gradient norm
    if any(v is not None for v in gnorm):
        vals = [v for v in gnorm if v is not None]
        e.plot(steps, gnorm, lw=0.6, color=MUTED)
        clipped = sum(1 for v in vals if v > 1.0)
        e.axhline(1.0, color=ALARM, lw=0.7, ls="--")
        e.text(0.97, 1.0, "clip", transform=e.get_yaxis_transform(),
               fontsize=SMALL_PT, color=META_GREY, va="bottom", ha="right")
        e.set_title(f"Gradient norm, {clipped/len(vals)*100:.0f}% above clip")
        if max(vals) / max(1e-9, min(vals)) > 50:
            e.set_yscale("log")
    e.set_xlabel("step"); e.set_ylabel("gradient norm")
    e.margins(0.04)

    # (f) tokens seen
    if any(v is not None for v in toks):
        f.plot(steps, toks, lw=0.9, color=FOCAL)
        f.yaxis.set_major_formatter(FuncFormatter(_thousands))
        f.set_title(f"Tokens processed: {_thousands(toks[-1], None)}")
    f.set_xlabel("step"); f.set_ylabel("tokens seen")
    f.margins(0.04)

    for ax, letter in zip([a, b, c, d, e, f], "abcdef"):
        _panel_letter(ax, letter)

    fig.tight_layout(h_pad=1.4, w_pad=1.2)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    width_in = fig.get_size_inches()[0]
    plt.close(fig)

    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "panels": 6,
        "figsize_in": [round(x, 2) for x in (7.2, 4.4)],
        "saved_width_in": round(float(width_in), 2),
        "logged_steps": len(metrics),
        "evaluations": len(ev),
        "caption": (
            "Training diagnostics for one pretraining run of a 98.3M-parameter "
            "decoder-only transformer on WikiText-103 (CC BY-SA). Unit of "
            "replication: one run, n=1 -- no seed variance was measured, so no "
            "panel carries an interval and a difference smaller than unmeasured "
            "run-to-run variation cannot be read as real. (a) training "
            "cross-entropy against the uniform-prediction reference ln(V). "
            "(b) validation cross-entropy, best step circled. (c) validation "
            "perplexity, log scale. (d) learning rate, linear warmup then "
            "cosine decay. (e) gradient norm against the clipping threshold. "
            "(f) cumulative tokens processed."),
    }


def summarise_metrics(metrics: list[dict]) -> dict:
    """The numbers a report quotes, computed once from the log."""
    train = [r["train_loss"] for r in metrics]
    ev = [r for r in metrics if "val_loss" in r]
    out: dict = {
        "logged_steps": len(metrics),
        "first_train_loss": train[0] if train else None,
        "final_train_loss": train[-1] if train else None,
        "min_train_loss": min(train) if train else None,
        "evaluations": len(ev),
        "final_tokens_seen": metrics[-1].get("tokens_seen") if metrics else None,
        "all_finite": all(math.isfinite(v) for v in train),
    }
    if ev:
        losses = [r["val_loss"] for r in ev]
        best = min(range(len(losses)), key=lambda i: losses[i])
        out.update({
            "best_val_loss": losses[best],
            "best_val_step": ev[best]["step"],
            "final_val_loss": losses[-1],
            "final_val_perplexity": math.exp(min(losses[-1], 20)),
            "val_rose_after_best": losses[-1] > losses[best],
            "rise_from_best": round(losses[-1] - losses[best], 6),
            "rise_interpretation": (
                "The last evaluation is worse than the best. With one run and "
                "no measured seed variance, noise and the onset of "
                "overfitting cannot be distinguished."
                if losses[-1] > losses[best] else
                "Validation was still at its best at the last evaluation."),
        })
    gn = [r["grad_norm"] for r in metrics if r.get("grad_norm") is not None]
    if gn:
        out["grad_norm"] = {
            "max": max(gn), "median": sorted(gn)[len(gn) // 2],
            "fraction_above_1": round(sum(1 for v in gn if v > 1.0) / len(gn), 4),
        }
    return out
