"""B2/B9: the pretraining loop, with validation, checkpointing and resumption.

Design constraints, and why each one is here
--------------------------------------------
**Resumption must be exact, including the data stream.** The usual resumption
bug is not in the weights: it is that the data loader restarts from the
beginning, so a resumed run re-reads tokens the model has already seen while
the step counter says otherwise. Weights and optimiser state look perfect and
the loss curve looks plausible. This loop therefore treats the position in the
token stream as part of the checkpoint, and `test_resume_is_exact` compares
the actual token batches across a resume, not just the losses.

**The learning rate is a pure function of the step**, never accumulated state.
A scheduler carrying its own counter is one more thing to restore and one more
way for a resumed run to follow a different curve from the one it reports.

**The test split is sealed before training starts** and the loop never opens
it. `assert_sealed` is checked at construction, not at evaluation time: by the
time you are evaluating, training has already happened.

**Checkpoints are written atomically.** A checkpoint half-written when a job is
killed is worse than no checkpoint: it is a file that looks resumable. Write to
a temporary path, fsync, then rename.

**Every run is signed** (research/tracking/experiment.py) over the config, the
corpus manifest digest and the final metrics. The signature attests to what
was run and on what data. It says nothing about whether the result is any
good, and the record says so in those words.

What this does NOT do
---------------------
No distributed training, no pipeline or tensor parallelism, no ZeRO. One GPU,
one process. Gradient accumulation is the only way it reaches a large effective
batch, and that is sufficient for the ladder measured on the 4090.
"""

from __future__ import annotations

import json
import math
import os
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from research.safe_load import load_checkpoint as _safe_torch_load


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
class TokenStream:
    """A memory-mapped uint16 token file, read in fixed-size windows.

    Position is explicit and serialisable: `state_dict` is what makes exact
    resumption possible. Tokens are uint16, which caps the vocabulary at 65535
    -- true for every rung here (50304) and checked rather than assumed.
    """

    def __init__(self, path: Path, context: int, batch_size: int,
                 seed: int, split: str):
        self.path = Path(path)
        self.context = context
        self.batch_size = batch_size
        self.seed = seed
        self.split = split
        self._tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        if len(self._tokens) < context + 1:
            raise ValueError(
                f"{path} holds {len(self._tokens)} tokens, fewer than one "
                f"window of {context + 1}")
        self._position = 0
        self._epoch = 0
        self._order = self._shuffled_order(0)

    @property
    def n_windows(self) -> int:
        return (len(self._tokens) - 1) // self.context

    def _shuffled_order(self, epoch: int) -> np.ndarray:
        # Derived from (seed, split, epoch), so the order is reproducible from
        # the checkpoint alone and differs between train and validation.
        # crc32, not hash(): Python randomises str hashes per process
        # (PYTHONHASHSEED), so hash(split) gave every process its own order. A
        # run resumed in a new process re-read some windows and skipped others
        # while its position said otherwise, and two evaluations with the same
        # seed in two processes read different validation windows.
        ss = np.random.SeedSequence(
            entropy=self.seed,
            spawn_key=(zlib.crc32(self.split.encode("utf-8")), epoch))
        return np.random.default_rng(ss).permutation(self.n_windows)

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for _ in range(self.batch_size):
            if self._position >= len(self._order):
                self._epoch += 1
                self._order = self._shuffled_order(self._epoch)
                self._position = 0
            w = int(self._order[self._position])
            self._position += 1
            lo = w * self.context
            chunk = self._tokens[lo: lo + self.context + 1].astype(np.int64)
            xs.append(torch.from_numpy(chunk[:-1]))
            ys.append(torch.from_numpy(chunk[1:]))
        x = torch.stack(xs).to(device, non_blocking=True)
        y = torch.stack(ys).to(device, non_blocking=True)
        return x, y

    def state_dict(self) -> dict:
        return {"position": self._position, "epoch": self._epoch,
                "seed": self.seed, "split": self.split,
                "context": self.context, "batch_size": self.batch_size,
                "n_windows": self.n_windows}

    def load_state_dict(self, st: dict) -> None:
        # Refuse to restore across a changed stream: silently continuing would
        # mean the step counter no longer describes what the model has seen.
        for k in ("seed", "split", "context", "batch_size", "n_windows"):
            if st[k] != self.state_dict()[k]:
                raise ValueError(
                    f"token stream changed: {k} was {st[k]}, now "
                    f"{self.state_dict()[k]}. Resuming would re-read or skip "
                    f"tokens while the step count claimed otherwise.")
        self._epoch = st["epoch"]
        self._order = self._shuffled_order(self._epoch)
        self._position = st["position"]


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------
def lr_at(step: int, total: int, peak: float, warmup: int,
          min_ratio: float) -> float:
    """Linear warmup then cosine decay. A pure function of the step.

    Carrying scheduler state would be one more thing to restore and one more
    way for a resumed run to follow a curve other than the one it reports.
    """
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    if step >= total:
        return peak * min_ratio
    progress = (step - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak * (min_ratio + (1.0 - min_ratio) * cosine)


@dataclass
class TrainState:
    step: int = 0
    tokens_seen: int = 0
    best_val_loss: float = float("inf")
    wall_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def save_checkpoint(path: Path, *, model, optimizer, stream: TokenStream,
                    state: TrainState, config: dict, backend: dict) -> None:
    """Atomic: temp file, fsync, rename. A half-written checkpoint is worse
    than none, because it looks resumable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "stream": stream.state_dict(),
        "train_state": asdict(state),
        "config": config,
        "backend": backend,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else None),
        "format_version": 1,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    # Durability of the rename itself: without this the directory entry can be
    # lost on power failure while the file's bytes are safely on disk.
    dirfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dirfd)
    finally:
        os.close(dirfd)


def load_checkpoint(path: Path, *, model, optimizer, stream: TokenStream,
                    device: torch.device) -> TrainState:
    """Restore everything, including the data position.

    map_location="cpu", not the device: RNG states are ByteTensors that
    set_rng_state requires on the CPU, and load_state_dict copies into the
    destination parameters anyway.
    """
    ck = _safe_torch_load(Path(path))
    if ck.get("format_version") != 1:
        raise ValueError(f"unknown checkpoint format {ck.get('format_version')}")
    model.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])
    stream.load_state_dict(ck["stream"])
    torch.set_rng_state(ck["torch_rng"].cpu())
    if ck.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in ck["cuda_rng"]])
    return TrainState(**ck["train_state"])


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, stream: TokenStream, device: torch.device, batches: int,
             autocast_dtype: torch.dtype | None) -> dict:
    """Mean cross-entropy over a fixed number of validation batches.

    Evaluation runs on its own stream with its own position, so it never
    consumes training data and never advances the training stream.
    """
    was_training = model.training
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = stream.next_batch(device)
        if autocast_dtype is not None:
            with torch.autocast(device.type, dtype=autocast_dtype):
                loss = _loss(model, x, y)
        else:
            loss = _loss(model, x, y)
        losses.append(loss.item())
    if was_training:
        model.train()
    mean = float(np.mean(losses))
    return {
        "val_loss": mean,
        "val_perplexity": float(np.exp(min(mean, 20.0))),  # guard the overflow
        "batches": batches,
        "std": float(np.std(losses, ddof=1)) if len(losses) > 1 else None,
        # The spread over batches is sampling noise within one model, not
        # run-to-run variation. It does not bound reproducibility.
        "std_meaning": "spread across validation batches of a single model",
    }


def _loss(model, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy for either model convention.

    The benchmark's TinyGPT.forward takes one sequence and returns the loss
    itself, computing the shift internally; a plain LM returns logits. Calling
    the wrong one does not fail loudly -- a scalar reshaped as logits raises
    somewhere unrelated -- so the convention is chosen explicitly here, by
    preferring an explicit `.logits` method when the model offers one.
    """
    get_logits = getattr(model, "logits", None)
    logits = get_logits(x) if callable(get_logits) else model(x)
    if isinstance(logits, tuple):
        logits = logits[0]
    if logits.dim() < 2:
        raise TypeError(
            f"the model returned a {logits.dim()}-dimensional tensor where "
            f"logits were expected. A model whose forward() returns the loss "
            f"must expose a .logits(x) method for this trainer to use.")
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------
def train(*, model, optimizer, train_stream: TokenStream,
          val_stream: TokenStream, device: torch.device,
          total_steps: int, grad_accum: int, lr_peak: float,
          warmup_steps: int, lr_min_ratio: float, grad_clip: float,
          eval_every: int, eval_batches: int, checkpoint_every: int,
          out_dir: Path, config: dict, backend: dict,
          state: TrainState | None = None,
          autocast_dtype: torch.dtype | None = None,
          log: list | None = None,
          schedule_steps: int | None = None) -> tuple[TrainState, list]:
    """Run to total_steps. Returns the final state and the metric log.

    schedule_steps is the horizon of the learning-rate schedule (default: total_steps). A caller that trains in chunks
    (stopping at total_steps = the chunk's end, then calling again) must pass the run's full length here: otherwise the
    cosine restarts at every chunk. That happened to the 21 Dec 2026 pretraining run (chunks of 200 steps): its learning
    rate sat at the minimum for most of the run.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = state or TrainState()
    log = log if log is not None else []
    model.train()
    t0 = time.perf_counter()

    while state.step < total_steps:
        lr = lr_at(state.step, schedule_steps or total_steps, lr_peak, warmup_steps, lr_min_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            x, y = train_stream.next_batch(device)
            if autocast_dtype is not None:
                with torch.autocast(device.type, dtype=autocast_dtype):
                    loss = _loss(model, x, y)
            else:
                loss = _loss(model, x, y)
            # Divide before backward so the accumulated gradient is the mean
            # over the effective batch, not its sum: otherwise the effective
            # learning rate scales with grad_accum without anyone saying so.
            (loss / grad_accum).backward()
            accum_loss += loss.item() / grad_accum
            state.tokens_seen += x.numel()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), grad_clip).item()
        optimizer.step()
        state.step += 1

        entry = {"step": state.step, "train_loss": accum_loss, "lr": lr,
                 "grad_norm": grad_norm, "tokens_seen": state.tokens_seen}

        if eval_every and state.step % eval_every == 0:
            entry.update(evaluate(model, val_stream, device, eval_batches,
                                  autocast_dtype))
            if entry["val_loss"] < state.best_val_loss:
                state.best_val_loss = entry["val_loss"]
                entry["is_best"] = True

        log.append(entry)
        with open(out_dir / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(entry) + "\n")
            fh.flush()
            os.fsync(fh.fileno())     # a killed job keeps every logged step

        if checkpoint_every and state.step % checkpoint_every == 0:
            state.wall_seconds += time.perf_counter() - t0
            t0 = time.perf_counter()
            save_checkpoint(out_dir / "checkpoint.pt", model=model,
                            optimizer=optimizer, stream=train_stream,
                            state=state, config=config, backend=backend)

    state.wall_seconds += time.perf_counter() - t0
    return state, log
