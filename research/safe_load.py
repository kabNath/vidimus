"""Checkpoint loading that does not execute the checkpoint.

`torch.load(..., weights_only=False)` unpickles arbitrary Python objects, so a
checkpoint file is executable code: loading one from an untrusted source runs
whatever it contains. Every load in this repository used that flag.

Measured: the project's own checkpoints load fine with weights_only=True --
they hold only OrderedDicts, dicts, tensors and ints. The unsafe flag bought
nothing and was removed.

There is no silent fallback. If a checkpoint genuinely needs the pickle path,
the caller has to pass trust_pickle=True and say why, because a fallback that
quietly downgrades to arbitrary-code execution is worse than an error: it is
the same vulnerability with the warning removed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_checkpoint(path: str | Path, *, map_location: str = "cpu",
                    trust_pickle: bool = False, reason: str = "") -> Any:
    """Load a checkpoint without unpickling arbitrary objects by default."""
    import torch

    path = Path(path)
    if trust_pickle:
        if not reason:
            raise ValueError(
                "trust_pickle=True requires a reason: it permits arbitrary "
                "code execution from the checkpoint file, and a call that "
                "cannot say why should not be making that trade.")
        return torch.load(path, map_location=map_location, weights_only=False)

    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as e:
        raise RuntimeError(
            f"{path} does not load in safe mode: {type(e).__name__}: "
            f"{str(e)[:200]}\n"
            f"The file holds objects that only pickle can reconstruct, which "
            f"means loading it executes code from it. If this checkpoint is "
            f"one you produced and you accept that, call with "
            f"trust_pickle=True and a reason. Do not use it on a checkpoint "
            f"from anywhere else.") from e
