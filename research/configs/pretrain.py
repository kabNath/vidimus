"""B2: pretraining configurations, from the measured 4090 benchmarks.

Status: all three rungs MEASURED on lab602-4090, 2026-12-21. Nothing in the
LADDER_AS_MEASURED table below is extrapolated any more.

What the measurements corrected
-------------------------------
The previous version of this file extrapolated rungs 1 and 2 from the 124M
anchor by holding MFU fixed. That was wrong, and by a lot:

    rung    extrapolated      measured    error
    30M        362,939       257,093      +41.2% optimistic
    57M        212,018       171,885      +23.3% optimistic

MFU is not constant across scale. Measured: 30.2% / 39.0% / 45.7%, monotone in
size. The direction was flagged in the previous version; the magnitude was not
knowable without the runs. Every throughput here is now measured, and the
extrapolation machinery has been removed rather than left available to be
reused by accident.

Each measured MFU reconciles with its own throughput and the FLOP model to
within 0.1%, so the three runs are internally consistent:

    30M    193.94 MFLOP/tok x 257,093 = 49.86 TFLOP/s -> 30.18% (reported 30.2)
    57M    375.14 MFLOP/tok x 171,885 = 64.48 TFLOP/s -> 39.03% (reported 39.0)
    124M   855.38 MFLOP/tok x  88,272 = 75.51 TFLOP/s -> 45.71% (reported 45.7)

THE OPEN DESIGN PROBLEM: context is not constant across rungs
------------------------------------------------------------
The benchmarks ran rungs 1 and 2 at context 512 and rung 3 at context 1024.
That is fine for a throughput benchmark and wrong for a controlled scaling
study: context changes both the FLOP mix (attention is 7.3% / 8.4% / 13.2% of
FLOP/token across the three) and what the model can learn from each example.
A loss difference between rung 2 and rung 3 would then confound SCALE with
CONTEXT, and no amount of care downstream can separate them afterwards.

So this file carries two tables, and they are not interchangeable:

  LADDER_AS_MEASURED   the geometries that actually ran. Throughput and hours
                       are measured. Valid as an engineering benchmark. NOT a
                       controlled scaling comparison.

  LADDER_CONTROLLED    context fixed at 1024 for every rung, which is what a
                       scaling study needs. Rung 3 is unchanged and measured;
                       rungs 1 and 2 have NO measured throughput at 1024 and
                       no hour estimate is given for them here. They must be
                       re-benchmarked before any budget is planned around them.

Choosing between them is a scientific decision, not a configuration detail:
the ~10.4 GPU-hour total belongs to the as-measured mix and does not describe
the controlled ladder.
"""

from __future__ import annotations

from dataclasses import dataclass, field

PEAK_TFLOPS = 165.2          # RTX 4090 dense BF16, FP32 accumulate

HOST = {
    "host": "lab602-4090",
    "date_utc": "2026-12-21",
    "device": "NVIDIA GeForce RTX 4090",
    "vram_gib": 24,
    "torch": "2.6.0+cu124",
    "os": "Ubuntu 24.04 (WSL2)",
    "mode": "performance",
    "precision": "bf16 autocast",
    "caveat": "Synthetic uniformly-random tokens. Says nothing about language "
              "modelling quality: a benchmark that trains on noise measures "
              "the machine, not the model.",
}


@dataclass(frozen=True)
class PretrainConfig:
    name: str
    layers: int
    d_model: int
    heads: int
    context: int
    vocab_size: int = 50304        # padded to a multiple of 64 for alignment
    batch_size: int = 0
    grad_accum: int = 0
    lr_peak: float = 0.0
    lr_min_ratio: float = 0.1
    warmup_ratio: float = 0.01
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    betas: tuple[float, float] = (0.9, 0.95)
    tokens_per_param: int = 20
    # Measurement, or None. There is no extrapolation path: a row without a
    # measured throughput reports no hours rather than a guess.
    measured_tokens_per_second: float | None = None
    measured_mfu: float | None = None
    measured_vram_allocated_gib: float | None = None
    measured_vram_reserved_gib: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def params(self) -> int:
        """Pre-LN transformer with a tied head. Agrees with the built model to
        0.07% at all three rungs (research/tests/test_config_param_counts.py)."""
        emb = self.vocab_size * self.d_model + self.context * self.d_model
        per_block = 12 * self.d_model**2 + 13 * self.d_model
        return emb + self.layers * per_block + 2 * self.d_model

    @property
    def non_embedding_params(self) -> int:
        """What scaling work usually means by "parameters"."""
        return 12 * self.layers * self.d_model**2

    @property
    def token_budget(self) -> int:
        return self.tokens_per_param * self.params

    @property
    def flops_per_token(self) -> float:
        """6*(params - positional) + 12*L*d*ctx.

        Includes the tied head: that d x V matmul runs on every token, and
        omitting it understates the cost by 12.7% at rung 3.
        """
        pos = self.context * self.d_model
        return 6 * (self.params - pos) + 12 * self.layers * self.d_model * self.context

    @property
    def gpu_hours(self) -> float | None:
        """Compute time at MEASURED throughput, or None if unmeasured.

        Excludes data loading, evaluation, checkpointing and throttling, none
        of which has been measured.
        """
        if self.measured_tokens_per_second is None:
            return None
        return self.token_budget / self.measured_tokens_per_second / 3600

    @property
    def effective_batch_tokens(self) -> int:
        return self.batch_size * self.grad_accum * self.context

    def summary(self) -> dict:
        h = self.gpu_hours
        return {
            "name": self.name,
            "context": self.context,
            "params_millions": round(self.params / 1e6, 2),
            "non_embedding_millions": round(self.non_embedding_params / 1e6, 2),
            "token_budget_billions": round(self.token_budget / 1e9, 3),
            "tokens_per_second": (round(self.measured_tokens_per_second)
                                  if self.measured_tokens_per_second else None),
            "mfu": self.measured_mfu,
            "gpu_hours_compute_only": (round(h, 2) if h is not None else None),
            "effective_batch_tokens": self.effective_batch_tokens or None,
            "measured": self.measured_tokens_per_second is not None,
        }


# ---------------------------------------------------------------------------
# The geometries that actually ran. An engineering benchmark, not a controlled
# scaling comparison -- see the module docstring.
# ---------------------------------------------------------------------------
LADDER_AS_MEASURED: dict[str, PretrainConfig] = {
    "30m": PretrainConfig(
        name="30m", layers=6, d_model=384, heads=6, context=512,
        batch_size=32, grad_accum=8, lr_peak=1.0e-3,
        measured_tokens_per_second=257_093.0, measured_mfu=0.302,
        measured_vram_allocated_gib=5.31, measured_vram_reserved_gib=7.58,
        notes=["MFU 30.2% -- the smallest rung underutilises the tensor cores "
               "most, which is why extrapolating from the 124M anchor was 41% "
               "optimistic.",
               "16.42 GiB of 24 free: ample headroom to re-run at context 1024.",
               "Learning rate by width scaling from the anchor. Not swept."]),
    "57m": PretrainConfig(
        name="57m", layers=10, d_model=512, heads=8, context=512,
        batch_size=24, grad_accum=10, lr_peak=8.0e-4,
        measured_tokens_per_second=171_885.0, measured_mfu=0.390,
        measured_vram_allocated_gib=7.28, measured_vram_reserved_gib=9.35,
        notes=["10 layers, not 8: the earlier config in this file had the wrong "
               "depth and understated this rung by 10.5% of its parameters.",
               "14.65 GiB of 24 free.",
               "Learning rate by width scaling. Not swept."]),
    "124m": PretrainConfig(
        name="124m", layers=12, d_model=768, heads=12, context=1024,
        batch_size=16, grad_accum=8, lr_peak=6.0e-4,
        measured_tokens_per_second=88_272.0, measured_mfu=0.457,
        measured_vram_allocated_gib=17.35, measured_vram_reserved_gib=21.46,
        notes=["GPT-2 small geometry. The anchor for every earlier projection.",
               "Only 2.54 GiB of 24 free at batch 16. A deterministic kernel "
               "set needing more workspace may not fit; the reproducibility-mode "
               "batch size has not been measured.",
               "The sole rung whose standard checkpoint replay FAILED at 1e-5; "
               "it passes at exactly zero under deterministic execution."]),
}

# ---------------------------------------------------------------------------
# Context fixed at 1024 across rungs: what a controlled scaling study needs.
# Rungs 1 and 2 carry NO measured throughput here and therefore no hours.
# ---------------------------------------------------------------------------
LADDER_CONTROLLED: dict[str, PretrainConfig] = {
    "30m": PretrainConfig(
        name="30m-ctx1024", layers=6, d_model=384, heads=6, context=1024,
        batch_size=16, grad_accum=8, lr_peak=1.0e-3,
        notes=["UNMEASURED at context 1024. Re-benchmark before budgeting. "
               "Throughput will be lower than the 257,093 measured at 512: "
               "attention cost grows with context.",
               "Batch 16 is a placeholder; fit it with --batch-size 0."]),
    "57m": PretrainConfig(
        name="57m-ctx1024", layers=10, d_model=512, heads=8, context=1024,
        batch_size=12, grad_accum=10, lr_peak=8.0e-4,
        notes=["UNMEASURED at context 1024. Re-benchmark before budgeting.",
               "Batch 12 is a placeholder."]),
    "124m": LADDER_AS_MEASURED["124m"],      # already at 1024, already measured
}

RUNGS = ["30m", "57m", "124m"]


def ladder_summary(ladder: dict[str, PretrainConfig], label: str) -> dict:
    rows = [ladder[k].summary() for k in RUNGS]
    hours = [r["gpu_hours_compute_only"] for r in rows]
    measured = [r for r in rows if r["measured"]]
    contexts = {r["context"] for r in rows}
    out = {
        "ladder": label,
        "rows": rows,
        "contexts": sorted(contexts),
        "context_held_constant": len(contexts) == 1,
        "rungs_measured": f"{len(measured)}/{len(rows)}",
        "total_tokens_billions": round(
            sum(r["token_budget_billions"] for r in rows), 3),
    }
    if all(h is not None for h in hours):
        out["total_gpu_hours_compute_only"] = round(sum(hours), 2)
    else:
        out["total_gpu_hours_compute_only"] = None
        out["why_no_total"] = (
            "At least one rung has no measured throughput at its context. A "
            "total mixing measured and guessed rungs would read as a budget.")
    out["caveats"] = [
        "Compute time only. Data loading, evaluation, checkpointing and "
        "throttling are excluded and unmeasured.",
        "Measured on synthetic uniformly-random tokens. These figures bound "
        "the machine's throughput, not any language-modelling result.",
        "One run per rung. Run-to-run variation is unmeasured, so no rung has "
        "an interval; a difference between rungs smaller than that unmeasured "
        "variation cannot be read as real.",
        "Three sizes over one order of magnitude at a fixed 20x budget do not "
        "establish a scaling law. Report a slope with its fit interval and say "
        "'consistent with', never a fitted exponent presented as a law.",
    ]
    if not out["context_held_constant"]:
        out["caveats"].insert(0, (
            f"CONTEXT IS NOT CONSTANT across rungs ({sorted(contexts)}). Any "
            f"loss difference between rungs confounds scale with context. "
            f"These configurations are an engineering benchmark; they do not "
            f"support a scaling claim."))
    return out


if __name__ == "__main__":
    import json
    print(json.dumps([
        ladder_summary(LADDER_AS_MEASURED, "as-measured"),
        ladder_summary(LADDER_CONTROLLED, "controlled (context 1024)"),
    ], indent=2))
