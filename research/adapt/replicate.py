"""Re-score the saved B4 weights and compare with the recorded result.

    python -m research.adapt.replicate --run <adapt run> --base-run <pretraining run> \
        --data-dir <data> --arm without_cpt__lora --out <dir>

Why this exists: `b4.json` names no weights. It records six accuracies, and the six
`b4_*.pt` files carry no score, so hashing both proves nothing about their relation.
This loads one weights file, scores it on the SAME validation items, and says whether
the recorded number comes back.

It trains nothing, reads only the validation split, and never opens the sealed test
split. It writes one new file and refuses to overwrite one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def compare(recorded: dict, replicated: dict) -> dict:
    """Same count is a replication. Anything else is reported as it is."""
    a, b = recorded["_overall"], replicated["_overall"]
    if a["n"] != b["n"]:
        raise ValueError(f"recorded on {a['n']} items, replicated on {b['n']}: not comparable")
    per_task = {
        t: {"recorded": recorded[t]["correct"], "replicated": replicated[t]["correct"],
            "n": replicated[t]["n"]}
        for t in recorded if not t.startswith("_") and "correct" in recorded[t]
    }
    return {
        "n": a["n"],
        "recorded_correct": a["correct"],
        "replicated_correct": b["correct"],
        "difference": b["correct"] - a["correct"],
        "same_total": a["correct"] == b["correct"],
        "same_per_task": all(v["recorded"] == v["replicated"] for v in per_task.values()),
        "per_task": per_task,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--base-run", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    import torch
    from tokenizers import Tokenizer

    from research.adapt.data import stratified_sample
    from research.adapt.lora import apply_lora, make_attention_adaptable
    from research.adapt.phases import score_model
    from research.adapt.pipeline import _load_examples, greedy_answer, load_base
    from research.safe_load import load_checkpoint

    target = args.out / f"b4_replication_{args.arm}.json"
    if target.exists():
        raise SystemExit(f"{target} exists; this tool never overwrites a result")
    torch.set_num_threads(args.threads)
    cpu = torch.device("cpu")

    receipt = args.run / "b4.json"
    metrics = json.loads(receipt.read_text())["metrics"]
    recorded = metrics["arms"][args.arm]
    baseline = json.loads((args.run / "b4_baseline.json").read_text())["sample"]
    val = _load_examples(args.run / "tasks_val.jsonl")
    items, _ = stratified_sample(val, baseline["score_items"], seed=baseline["seed"])

    weights = args.run / f"b4_{args.arm}.pt"
    saved = load_checkpoint(weights)
    arm, method = args.arm.split("__")
    if (saved["arm"], saved["method"]) != (arm, method):
        raise SystemExit(f"{weights.name} says it is {saved['arm']}__{saved['method']}")

    start = args.base_run if arm == "without_cpt" else args.run / "b3"
    model, preset, cfg, _ = load_base(start, cpu)
    if method != "full":
        make_attention_adaptable(model)
        c = recorded["config"]
        apply_lora(model, r=c["rank"], alpha=c["alpha"], quantise_base=method == "qlora")
    model.load_state_dict(saved["model"], strict=True)
    tok = Tokenizer.from_file(str(args.data_dir / f"tokenizer-{cfg.get('vocab') or 16384}.json"))

    t0 = time.time()
    score = score_model(
        lambda e: greedy_answer(model, tok, cpu, e.prompt, context=preset.block_size), items)
    out = {
        "schema": "vidimus.b4-replication.v1",
        "arm": args.arm,
        "receipt_sha256": file_sha256(receipt),
        "weights": {"file": weights.name, "sha256": file_sha256(weights)},
        "validation_split_sha256": file_sha256(args.run / "tasks_val.jsonl"),
        "comparison": compare(recorded["val_after"], score),
        "score": score,
        "device": "cpu, float32",
        "seconds": round(time.time() - t0, 1),
        "made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "does_not_show": [
            "that the recorded training produced these weights: only that they score this today",
            "anything on the sealed test split, which was not opened",
        ],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2))
    print(args.arm, json.dumps({k: v for k, v in out["comparison"].items() if k != "per_task"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
