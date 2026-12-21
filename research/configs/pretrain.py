"""B2: pretraining configurations, anchored on the measured 4090 throughput.

Where the numbers come from
---------------------------
One configuration here is measured and the rest are extrapolated, and the
difference is recorded in every entry rather than left to the reader:

  124M   MEASURED on lab602-4090, 2026-12-21: 88,272 tok/s at batch 16 /
         context 1024, 75.46 TFLOP/s, MFU 45.7% against the 165.2 TFLOP/s
         dense-BF16 peak, 21.46 GiB reserved of 24. The reported throughput
         reconciles with the FLOP model to within 0.004%.

  30M, 57M, 355M   EXTRAPOLATED from that single point by the analytic FLOP
         model. Smaller models are usually less efficient per FLOP, not more --
         they underutilise the tensor cores -- so the smaller projections are
         optimistic and the ladder's wall-clock total is a lower bound.
         Each is measured before it is quoted.

What three sizes can and cannot support
---------------------------------------
Four points over one order of magnitude of parameters, at one token budget
ratio, on one architecture family, one dataset and one GPU. That can show
whether loss falls monotonically with scale under a fixed recipe, and can
estimate a local slope. It cannot establish a scaling law: the published ones
rest on many more points, several budget ratios, and independently varied
data. Any write-up says "consistent with" and gives the slope with its fit
interval, never "we find the scaling exponent to be".

The token budget is 20x parameters throughout -- the Chinchilla-optimal ratio.
For 124.39M that is 2.488e9 tokens, which is where the 7.84 GPU-hour figure
comes from. Holding the ratio fixed across sizes is what makes the comparison
a scale comparison rather than a budget comparison; it also means the study
says nothing about the budget dimension, which is a separate experiment.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field

# --- the measured anchor ----------------------------------------------------
MEASURED = {
    "host": "lab602-4090",
    "date_utc": "2026-12-21",
    "device": "NVIDIA GeForce RTX 4090",
    "vram_gib": 24,
    "torch": "2.6.0+cu124",
    "params": 124_390_000,
    "batch_size": 16,
    "context": 1024,
    "tokens_per_second": 88_272,
    "achieved_tflops": 75.46,
    "mfu": 0.457,
    "peak_tflops_reference": 165.2,
    "peak_vram_allocated_gib": 17.35,
    "peak_vram_reserved_gib": 21.46,
    "mode": "performance",
    "precision": "bf16 autocast",
}

PEAK_TFLOPS = MEASURED["peak_tflops_reference"]


@dataclass(frozen=True)
class PretrainConfig:
    name: str
    layers: int
    d_model: int
    heads: int
    context: int
    vocab_size: int
    batch_size: int
    grad_accum: int
    lr_peak: float
    lr_min_ratio: float = 0.1
    warmup_ratio: float = 0.01
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    betas: tuple[float, float] = (0.9, 0.95)
    tokens_per_param: int = 20
    throughput_source: str = "extrapolated"
    measured_tokens_per_second: float | None = None
    notes: list[str] = field(default_factory=list)

    # --- derived -----------------------------------------------------------
    @property
    def params(self) -> int:
        """Parameter count for a pre-LN transformer with a tied head.

        Embeddings: vocab*d (tied with the output head, counted once) + ctx*d.
        Per block: attention 4*d^2 + 4*d (qkv+proj, with bias), MLP 8*d^2 + 5*d
        (two 4x matrices, biases), two LayerNorms 4*d. Final LayerNorm 2*d.
        """
        emb = self.vocab_size * self.d_model + self.context * self.d_model
        per_block = 12 * self.d_model**2 + 13 * self.d_model
        return emb + self.layers * per_block + 2 * self.d_model

    @property
    def token_budget(self) -> int:
        return self.tokens_per_param * self.params

    @property
    def flops_per_token(self) -> float:
        """6*(params - positional) + 12*L*d*ctx.

        The second term is attention's sequence-dependent cost. The first
        excludes positional embeddings, which are a lookup, but INCLUDES the
        tied head: that d x V matmul runs on every token, and leaving it out
        understates the cost by 13% at this size.
        """
        pos = self.context * self.d_model
        return 6 * (self.params - pos) + 12 * self.layers * self.d_model * self.context

    @property
    def tokens_per_second(self) -> float:
        """Measured where we have it; otherwise scaled by FLOP cost per token."""
        if self.measured_tokens_per_second is not None:
            return self.measured_tokens_per_second
        anchor = CONFIGS["124m"]
        return (anchor.measured_tokens_per_second
                * anchor.flops_per_token / self.flops_per_token)

    @property
    def gpu_hours(self) -> float:
        """Compute time only. Excludes data loading, evaluation, checkpointing
        and thermal throttling, none of which has been measured here."""
        return self.token_budget / self.tokens_per_second / 3600

    @property
    def effective_batch_tokens(self) -> int:
        return self.batch_size * self.grad_accum * self.context

    def summary(self) -> dict:
        return {
            "name": self.name,
            "params_millions": round(self.params / 1e6, 2),
            "token_budget_billions": round(self.token_budget / 1e9, 3),
            "tokens_per_second": round(self.tokens_per_second),
            "throughput_source": self.throughput_source,
            "gpu_hours_compute_only": round(self.gpu_hours, 2),
            "effective_batch_tokens": self.effective_batch_tokens,
            "mfu_implied": round(
                self.tokens_per_second * self.flops_per_token / (PEAK_TFLOPS * 1e12), 4),
            # For an extrapolated row this equals the anchor's MFU by
            # construction -- the throughput was derived by holding MFU fixed.
            # It is not a prediction, and reading it as one would turn an
            # assumption into a result.
            "mfu_is_tautological": self.measured_tokens_per_second is None,
        }


# Learning rates follow the usual inverse-sqrt-of-width scaling from the 124M
# anchor (6e-4, the GPT-2 small value). This is a convention, not a tuned
# result: no learning-rate sweep has been run, and the configs say so.
CONFIGS: dict[str, PretrainConfig] = {
    "30m": PretrainConfig(
        name="30m", layers=6, d_model=384, heads=6, context=1024,
        vocab_size=50257, batch_size=32, grad_accum=4, lr_peak=1.0e-3,
        notes=["Throughput extrapolated; small models typically miss peak MFU "
               "by more than large ones, so this is optimistic.",
               "Learning rate by width scaling, not swept."]),
    "57m": PretrainConfig(
        name="57m", layers=8, d_model=512, heads=8, context=1024,
        vocab_size=50257, batch_size=24, grad_accum=5, lr_peak=8.0e-4,
        notes=["Throughput extrapolated.",
               "Learning rate by width scaling, not swept."]),
    "124m": PretrainConfig(
        name="124m", layers=12, d_model=768, heads=12, context=1024,
        vocab_size=50257, batch_size=16, grad_accum=8, lr_peak=6.0e-4,
        throughput_source="measured on lab602-4090 2026-12-21",
        measured_tokens_per_second=88_272.0,
        notes=["The anchor. Batch 16 fitted in performance mode at 21.46 GiB "
               "reserved of 24, leaving 2.54 GiB; a deterministic kernel set "
               "needing more workspace may not fit at this batch size.",
               "grad_accum 8 gives ~131k tokens per optimiser step, in the "
               "usual range for this size; not tuned."]),
    "355m": PretrainConfig(
        name="355m", layers=24, d_model=1024, heads=16, context=1024,
        vocab_size=50257, batch_size=8, grad_accum=16, lr_peak=3.0e-4,
        notes=["Stretch target. Throughput extrapolated AND the batch size is "
               "a guess: 355M parameters plus AdamW state is ~5.7 GiB before "
               "activations, and whether batch 8 fits at context 1024 has not "
               "been measured. Fit it before planning around this row.",
               "Not part of the three-point ladder unless it is measured."]),
}

LADDER = ["30m", "57m", "124m"]


def ladder_summary() -> dict:
    rows = [CONFIGS[k].summary() for k in LADDER]
    total = sum(r["gpu_hours_compute_only"] for r in rows)
    return {
        "rows": rows,
        "total_gpu_hours_compute_only": round(total, 2),
        "caveats": [
            "Compute time only. Data loading, evaluation, checkpointing and "
            "throttling are excluded and unmeasured.",
            "Two of the three throughputs are extrapolated from one measured "
            "point and are optimistic for the smaller models.",
            "Three sizes over one order of magnitude at a fixed 20x budget do "
            "not establish a scaling law. Report a slope with its interval, "
            "'consistent with', never a fitted exponent presented as a law.",
            "A single run per size gives no seed variance. Either run seeds or "
            "say plainly that run-to-run variation is unmeasured.",
        ],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(ladder_summary(), indent=2))
