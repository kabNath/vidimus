"""Check an existing SafeTensors export against its checkpoint. Writes one receipt, changes nothing else.

    python -m research.posttrain.check_export --run-dir <run> --data-dir <data> --out <file.json>

`export` compared logits on three short sequences. This goes further, on the files as they are on disk:

1. every tensor of the checkpoint, converted again, equals the exported one, bit for bit;
2. the exported model, loaded by `transformers` alone, gives the recorded test perplexity.

Runs on the CPU in float32. The recorded figure was measured on a GPU under bf16 autocast, so (2) is expected to be close, not
identical: the difference is reported, with no tolerance chosen after the fact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def compare_tensors(converted: dict, exported: dict) -> dict:
    """Same names, same shapes, same bits. The tied head is not stored, so it is left out on both sides."""
    import torch
    want = {k: v for k, v in converted.items() if k != "lm_head.weight"}
    different = [k for k in want if k in exported
                 and not (want[k].shape == exported[k].shape and torch.equal(want[k].float(), exported[k]))]
    return {"tensors": len(want), "missing": sorted(set(want) - set(exported)),
            "unexpected": sorted(set(exported) - set(want)), "different": different,
            "identical": not different and set(want) == set(exported)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; this tool never overwrites a result")

    import torch
    from safetensors.torch import load_file
    from transformers import GPT2LMHeadModel

    from research.posttrain.evaluate import evaluate_perplexity, read_parquet_text, tokenise_text
    from research.posttrain.export import convert_state_dict
    from research.posttrain.pipeline import build_model_from_config
    from research.safe_load import load_checkpoint

    torch.set_num_threads(args.threads)
    t0 = time.time()
    export = args.run_dir / "posttrain" / "hf_export"
    ck_path = args.run_dir / "checkpoint.pt"
    ck = load_checkpoint(ck_path)
    model, preset = build_model_from_config(ck["config"], ck["config"].get("vocab") or 16384)
    model.load_state_dict(ck["model"])
    tensors = compare_tensors(convert_state_dict(model), load_file(str(export / "model.safetensors")))

    class Exported(torch.nn.Module):
        """Only what the evaluator asks of a model."""
        def __init__(self):
            super().__init__()
            self.hf = GPT2LMHeadModel.from_pretrained(str(export), dtype=torch.float32)

        def logits(self, x):
            return self.hf(x).logits

    shard = next((args.data_dir / "wikitext-103-raw-v1").glob("test-*.parquet"))
    ids = tokenise_text(export / "tokenizer.json", read_parquet_text(shard))
    got = evaluate_perplexity(model=Exported().eval(), token_ids=ids, context=preset.block_size,
                              device=torch.device("cpu"), batch_size=args.batch_size, autocast_dtype=None)
    recorded = json.loads((args.run_dir / "posttrain" / "evaluate.json").read_text())["perplexity"]
    diff = got["cross_entropy_nats"] - recorded["cross_entropy_nats"]
    out = {
        "schema": "vidimus.export-check.v1",
        "checkpoint_sha256": sha256(ck_path),
        "files": {p.name: sha256(p) for p in sorted(export.iterdir()) if p.is_file()},
        "tensors": tensors,
        "test_perplexity_from_export": got,
        "recorded": {k: recorded[k] for k in ("cross_entropy_nats", "perplexity", "tokens_evaluated")},
        "difference_nats": diff,
        "relative_difference": diff / recorded["cross_entropy_nats"],
        "same_number_of_tokens": got["tokens_evaluated"] == recorded["tokens_evaluated"],
        "device": "cpu, float32; recorded: cuda, bf16 autocast",
        "seconds": round(time.time() - t0, 1),
        "made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if not math.isfinite(got["cross_entropy_nats"]):
        raise SystemExit("the export gives a non-finite loss")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("tensors", "difference_nats", "same_number_of_tokens", "seconds")}), got["perplexity"])
    return 0 if tensors["identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
