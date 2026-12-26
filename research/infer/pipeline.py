"""B8 runner: benchmark a real checkpoint and sign the receipts (B9).

Reads the checkpoint read-only. Refuses to run on GPU while another stage
holds the lock, because a benchmark sharing the card with a training run
measures contention.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.adapt.pipeline import (WORK, ensure_signing_key, load_base, log,
                                     sign_payload, write_trusted_keys)
from research.infer.bench import sweep
from research.infer.quantize import compare_variants


def _eval_tokens(data_dir: Path, vocab: int, n: int, length: int) -> torch.Tensor:
    """Held-out tokens for the quality comparison.

    Taken from the validation shard, never the final test set: a quantisation
    choice made against the test set is model selection on the test set.
    """
    import numpy as np
    for name in (f"val-{vocab}.bin", "val.bin"):
        f = data_dir / name
        if f.exists():
            arr = np.fromfile(f, dtype=np.uint16)
            need = n * length
            if arr.size < need:
                raise ValueError(f"{f} holds {arr.size} tokens, need {need}")
            return torch.from_numpy(
                arr[:need].astype("int64")).reshape(n, length)
    raise FileNotFoundError(
        f"no validation token file in {data_dir}. The quality comparison must "
        f"not run on the final test set.")


def cmd_bench(args) -> int:
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "b8_bench.json").exists() and not args.force:
        log("b8_bench.json exists; refusing to overwrite (pass --force)")
        return 0
    device = torch.device(args.device)
    model, preset, cfg, _ = load_base(Path(args.base_run), device)
    vocab = cfg.get("vocab") or 16384

    log(f"benchmarking on {device} "
        f"({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    result = sweep(model, vocab=vocab, device=device,
                   batches=tuple(args.batches), lengths=tuple(args.lengths),
                   decode_tokens=args.decode_tokens, repeats=args.repeats)
    result["model"] = {"n_layer": preset.n_layer, "n_embd": preset.n_embd,
                       "block_size": preset.block_size, "vocab": vocab,
                       "base_run": str(args.base_run)}
    (out / "b8_bench.json").write_text(json.dumps(result, indent=2))
    log(f"bench: {result['summary']}")
    return 0


def cmd_quantise(args) -> int:
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "b8_quantise.json").exists() and not args.force:
        log("b8_quantise.json exists; refusing to overwrite (pass --force)")
        return 0
    device = torch.device(args.device)
    model, preset, cfg, _ = load_base(Path(args.base_run), device)
    vocab = cfg.get("vocab") or 16384
    ids = _eval_tokens(Path(args.data_dir), vocab, args.eval_sequences,
                       min(args.eval_length, preset.block_size))

    log(f"comparing {len(args.variants)} variants on {ids.numel():,} "
        f"validation tokens")
    result = compare_variants(model, ids, device=device,
                              variants=tuple(args.variants), vocab=vocab,
                              bench_shape=(1, min(128, preset.block_size)),
                              repeats=args.repeats)
    result["eval_source"] = "validation shard (not the final test set)"
    result["model"] = {"n_layer": preset.n_layer, "n_embd": preset.n_embd,
                       "vocab": vocab, "base_run": str(args.base_run)}
    (out / "b8_quantise.json").write_text(json.dumps(result, indent=2))
    log(f"quantise: {result['summary']}")
    return 0


def cmd_attest(args) -> int:
    out = Path(args.out)
    kp, manifest = ensure_signing_key()
    anchor = write_trusted_keys(manifest, WORK / "trusted-keys.json")
    digests, per_receipt = {}, {}
    for name in ("b8_bench", "b8_quantise"):
        f = out / f"{name}.json"
        if f.exists():
            digests[name] = hashlib.sha256(f.read_bytes()).hexdigest()
            per_receipt[name] = json.loads(f.read_text()).get("device", "?")
    if not digests:
        log("no B8 receipts to attest")
        return 1

    # PER RECEIPT, not per run. A resume can leave a GPU bench beside a CPU
    # quantise comparison, and a single gpu_measured flag over the union would
    # then claim GPU measurement for a receipt that never saw a GPU. The
    # flag is true only when EVERY receipt was taken on one.
    devices = set(per_receipt.values())
    gpu_receipts = sorted(n for n, d in per_receipt.items()
                          if d.startswith("cuda"))
    cpu_receipts = sorted(n for n, d in per_receipt.items()
                          if not d.startswith("cuda"))
    on_gpu = bool(gpu_receipts) and not cpu_receipts
    body = {
        "schema": "vidimus.inference-benchmark.v1",
        "base_run": str(args.base_run),
        "receipt_digests": digests,
        "measured_on": sorted(devices),
        "device_per_receipt": per_receipt,
        "gpu_measured": on_gpu,
        "gpu_measured_receipts": gpu_receipts,
        "cpu_measured_receipts": cpu_receipts,
        "key_registered_at": str(anchor),
        "attests": ["these receipts are the ones this run produced",
                    "the signing key was registered before this record",
                    f"the measurements were taken on {sorted(devices)}"],
        "does_not_attest": [
            "that these figures hold on any other device",
            "that a quantised variant preserves task accuracy -- only the "
            "measured perplexity on the validation shard is covered",
            "that the decode figures represent a cached implementation",
        ] + ([] if on_gpu else
             [f"GPU performance for {cpu_receipts}: "
              f"{'those receipts were taken on CPU' if gpu_receipts else 'these receipts are CPU-only'}"]
             + ([f"a mixed run: {gpu_receipts} on GPU, {cpu_receipts} on CPU. "
                 f"Read each figure against device_per_receipt, not against "
                 f"this record as a whole"] if gpu_receipts else [])),
        "issued_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    signed = sign_payload(kp, body)
    (out / "inference.record.signed.json").write_text(json.dumps(signed, indent=2))
    log(f"attest OK, {len(digests)} receipt(s): {per_receipt}, "
        f"gpu_measured={on_gpu}"
        + (f" (MIXED: {gpu_receipts} on GPU, {cpu_receipts} on CPU)"
           if gpu_receipts and cpu_receipts else ""))
    return 0


STAGES = {"bench": cmd_bench, "quantise": cmd_quantise, "attest": cmd_attest}
ORDER = ["bench", "quantise", "attest"]


def main() -> int:
    ap = argparse.ArgumentParser(description="B8 inference benchmark runner")
    ap.add_argument("stage", choices=[*ORDER, "all"])
    ap.add_argument("--base-run", required=True)
    ap.add_argument("--data-dir", help="directory holding val-<vocab>.bin")
    ap.add_argument("--out", default=str(WORK / "inference"))
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--lengths", type=int, nargs="+", default=[64, 256])
    ap.add_argument("--decode-tokens", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--variants", nargs="+", default=["fp32", "bf16", "nf4"])
    ap.add_argument("--eval-sequences", type=int, default=16)
    ap.add_argument("--eval-length", type=int, default=256)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    stages = ORDER if args.stage == "all" else [args.stage]
    if "quantise" in stages and not args.data_dir:
        ap.error("--data-dir is required for quantise: the quality comparison "
                 "needs validation tokens, and must not use the test set")
    for s in stages:
        rc = STAGES[s](args)
        if rc != 0:
            log(f"stage {s} returned {rc}; stopping")
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
