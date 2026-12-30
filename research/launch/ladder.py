"""B2 controlled pretraining ladder (protocol P7 of spec-conformance-agentic docs/PROTOCOLS_REMAINING.md).

Pre-registered in spec-conformance-agentic docs/prereg/B2-ladder-2026-12-30.md before any rung ran. Everything that the
protocol left open is fixed here, once, for every rung:

* data and tokenizer: the prepared WikiText-103 files of the 21 Dec run (16,384-token byte-level BPE), checked by SHA-256;
* geometry: the 30m / 57m / 124m presets of research/configs/pretrain.py, all at context 1024 (LADDER_CONTROLLED), which
  with the 16,384 vocabulary give about 17 M, 40 M and 98 M parameters;
* budget: 4.96 tokens per parameter, the ratio of the 21 Dec 98.3 M run (its 487,965,484 tokens), so that run is the seed
  1234 point of the top rung and is not re-trained;
* step size: 98,304 tokens per optimiser step (12 x 8 x 1024), as in that run;
* optimiser and schedule: AdamW (0.9, 0.95), weight decay 0.1, warm-up 1 % of the steps, cosine to 10 % of the peak, gradient
  clip 1.0, bf16 autocast; peak learning rate from the preset (1.0e-3, 8.0e-4, 6.0e-4);
* seeds: 1234 and 1235 per rung;
* measurement: mean cross-entropy over one full pass of the validation file (every window once), not a 20-batch sample.

Subcommands:
  capacity            a few steps of each rung: memory, tokens/s, projected hours (nothing kept)
  run RUNG SEED       train one rung; writes runs/ladder/<rung>-s<seed>/ (checkpoint, metrics, receipt.json)
  eval-anchor         the same full-validation measurement on the 21 Dec checkpoint (rung 124m, seed 1234)
  summary             table of the receipts; fit only when the pre-registered conditions hold

Receipts are JSON with the SHA-256 of the data, the tokenizer, the code (git commit + this file) and the checkpoint. They are
not signed: no registered key exists yet (decision D11); signing them later is a separate, dated act.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(os.environ.get("AIB_WORK", "/mnt/d/ai-assurance-bench"))
DATA = WORK / "data"
OUT = WORK / "runs" / "ladder"
ANCHOR = WORK / "runs" / "20261221T171020Z"
STOP_FILE = WORK / "STOP"

TOKENS_PER_PARAMETER = 487_965_484 / 98_342_400        # 4.962, the 21 Dec run
BATCH, ACCUM, CONTEXT = 12, 8, 1024
TOKENS_PER_STEP = BATCH * ACCUM * CONTEXT              # 98,304
RUNGS = {
    "30m": dict(layers=6, d_model=384, heads=6, lr=1.0e-3),
    "57m": dict(layers=10, d_model=512, heads=8, lr=8.0e-4),
    "124m": dict(layers=12, d_model=768, heads=12, lr=6.0e-4),
}
SEEDS = (1234, 1235)
FILES = ("train-16384.bin", "val-16384.bin", "tokenizer-16384.json")


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def code_identity() -> dict:
    repo = Path(__file__).resolve().parents[2]
    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "research")),
            "ladder_py_sha256": sha256(Path(__file__))}


def build(rung: str, vocab: int):
    from research.launch.pipeline import build_model
    g = RUNGS[rung]
    model, _ = build_model(vocab, context=CONTEXT, layers=g["layers"], d_model=g["d_model"], heads=g["heads"])
    return model


def vocab_size() -> int:
    n = len(json.loads((DATA / "tokenizer-16384.json").read_text())["model"]["vocab"])
    if n != 16384:
        sys.exit(f"tokenizer has {n} entries, expected 16384")
    return n


def full_validation(model, device, autocast) -> dict:
    """Every validation window once, in a fixed order: the measurement of this protocol."""
    import numpy as np
    import torch
    from research.pretrain.trainer import TokenStream, _loss
    stream = TokenStream(DATA / "val-16384.bin", CONTEXT, BATCH, 0, "val")
    n = stream.n_windows // BATCH
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(n):
            x, y = stream.next_batch(device)
            with torch.autocast(device.type, dtype=autocast):
                losses.append(_loss(model, x, y).item())
    model.train()
    m = float(np.mean(losses))
    return {"val_loss_full": m, "val_ppl_full": math.exp(m), "windows": n * BATCH,
            "tokens": n * BATCH * CONTEXT, "batch_std": float(np.std(losses, ddof=1))}


def cmd_capacity(_args) -> int:
    import torch
    from research.pretrain.trainer import TokenStream, _loss
    dev = torch.device("cuda")
    rows = []
    for rung in RUNGS:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        model = build(rung, vocab_size()).to(dev).train()
        n = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1)
        tr = TokenStream(DATA / "train-16384.bin", CONTEXT, BATCH, 1, "train")
        times = []
        for step in range(8):
            torch.cuda.synchronize(); t = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            for _ in range(ACCUM):
                x, y = tr.next_batch(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = _loss(model, x, y) / ACCUM
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            torch.cuda.synchronize(); times.append(time.perf_counter() - t)
        tps = TOKENS_PER_STEP / (sum(times[3:]) / len(times[3:]))
        steps = int(TOKENS_PER_PARAMETER * n // TOKENS_PER_STEP)
        rows.append({"rung": rung, "params": n, "tokens_per_s": round(tps), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                     "steps": steps, "projected_hours": round(steps * TOKENS_PER_STEP / tps / 3600, 3), "finite_loss": math.isfinite(loss.item())})
        print(json.dumps(rows[-1]), flush=True)
        del model, opt
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / "capacity.json").write_text(json.dumps({"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                                                    "rows": rows, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
    return 0


def cmd_run(args) -> int:
    import torch
    from research.pretrain.trainer import TokenStream, TrainState, save_checkpoint, train
    rung, seed = args.rung, args.seed
    if rung == "124m" and seed == 1234 and not args.anchor_rerun:
        sys.exit("rung 124m seed 1234 is the 21 Dec run: measure it with eval-anchor, or re-train it with --anchor-rerun")
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    model = build(rung, vocab_size()).to(dev).train()
    n = sum(p.numel() for p in model.parameters())
    steps = int(TOKENS_PER_PARAMETER * n // TOKENS_PER_STEP)
    # --anchor-rerun (declared deviation, 30 Dec): the 21 Dec run's learning-rate schedule restarted every 200 steps (the
    # pipeline passed each chunk's end as the schedule horizon), so it is not a run of this protocol. Kept apart.
    out = OUT / (f"{rung}-s{seed}-rerun" if args.anchor_rerun else f"{rung}-s{seed}")
    if (out / "receipt.json").exists():
        sys.exit(f"{out} already has a receipt: not overwritten")
    out.mkdir(parents=True, exist_ok=True)
    plan = {"rung": rung, "seed": seed, "params": n, "geometry": {**RUNGS[rung], "context": CONTEXT}, "vocab": vocab_size(),
            "tokens_per_parameter": TOKENS_PER_PARAMETER, "steps": steps, "tokens_per_step": TOKENS_PER_STEP,
            "budget_tokens": steps * TOKENS_PER_STEP, "optimizer": "AdamW(0.9,0.95) wd 0.1", "warmup_steps": max(1, steps // 100),
            "lr_peak": RUNGS[rung]["lr"], "lr_min_ratio": 0.1, "grad_clip": 1.0, "precision": "bf16 autocast",
            "data_sha256": {f: sha256(DATA / f) for f in FILES}, "code": code_identity(),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    print(json.dumps(plan, indent=1), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=RUNGS[rung]["lr"], betas=(0.9, 0.95), weight_decay=0.1)
    tr = TokenStream(DATA / "train-16384.bin", CONTEXT, BATCH, seed, "train")
    va = TokenStream(DATA / "val-16384.bin", CONTEXT, BATCH, seed, "val")
    backend = {"mode": "performance", "deterministic_algorithms": False}
    torch.cuda.reset_peak_memory_stats()
    state, log = train(model=model, optimizer=opt, train_stream=tr, val_stream=va, device=dev, total_steps=steps,
                       grad_accum=ACCUM, lr_peak=RUNGS[rung]["lr"], warmup_steps=max(1, steps // 100), lr_min_ratio=0.1,
                       grad_clip=1.0, eval_every=200, eval_batches=20, checkpoint_every=10**9, out_dir=out,
                       config=plan, backend=backend, state=TrainState(), autocast_dtype=torch.bfloat16)
    peak = torch.cuda.max_memory_allocated() / 2**30
    save_checkpoint(out / "checkpoint.pt", model=model, optimizer=opt, stream=tr, state=state, config=plan, backend=backend)
    ev = full_validation(model, dev, torch.bfloat16)
    receipt = {"plan": plan, "steps_completed": state.step, "tokens_seen": state.tokens_seen,
               "wall_hours": round(state.wall_seconds / 3600, 4), "tokens_per_s": round(state.tokens_seen / max(state.wall_seconds, 1e-9)),
               "peak_gib": round(peak, 2), "best_val_loss_sampled": state.best_val_loss, **ev,
               "checkpoint_sha256": sha256(out / "checkpoint.pt"), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "signed": False, "signing_note": "no registered key exists (D11); unsigned on purpose"}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1))
    print(json.dumps({k: receipt[k] for k in ("steps_completed", "tokens_seen", "wall_hours", "val_loss_full", "val_ppl_full")}), flush=True)
    return 0


def cmd_eval_anchor(_args) -> int:
    import torch
    dev = torch.device("cuda")
    out = OUT / "124m-s1234"
    if (out / "receipt.json").exists():
        sys.exit("anchor already measured")
    model = build("124m", vocab_size()).to(dev)
    from research.safe_load import load_checkpoint
    ck = load_checkpoint(ANCHOR / "checkpoint.pt", map_location=dev)    # weights only: no arbitrary unpickling
    model.load_state_dict(ck["model"])
    ev = full_validation(model, dev, torch.bfloat16)
    plan = json.loads((ANCHOR / "plan.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    receipt = {"plan": {"rung": "124m", "seed": 1234, "params": plan["params"], "source": "21 Dec run, not re-trained",
                        "budget_tokens": plan["budget_tokens"], "tokens_per_parameter": plan["tokens_per_parameter"],
                        "data_sha256": {f: sha256(DATA / f) for f in FILES}, "code": code_identity()},
               "steps_completed": getattr(ck.get("train_state"), "step", None) if not isinstance(ck.get("train_state"), dict) else ck["train_state"].get("step"), **ev,
               "checkpoint_sha256": sha256(ANCHOR / "checkpoint.pt"), "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "signed": False}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1))
    print(json.dumps({k: receipt[k] for k in ("val_loss_full", "val_ppl_full", "tokens")}))
    return 0


def cmd_summary(args) -> int:
    rows = []
    for d in sorted(OUT.glob("*-s*")):
        if d.name.endswith("-rerun") != args.with_rerun and d.name.startswith("124m-s1234"):
            continue
        r = d / "receipt.json"
        if r.exists():
            j = json.loads(r.read_text())
            rows.append({"rung": j["plan"]["rung"], "seed": j["plan"]["seed"], "params": j["plan"]["params"],
                         "val_loss_full": round(j["val_loss_full"], 4), "wall_hours": j.get("wall_hours")})
    print(json.dumps(rows, indent=1))
    by = {}
    for r in rows:
        by.setdefault(r["rung"], []).append(r)
    complete = all(len(by.get(k, [])) == len(SEEDS) for k in RUNGS)
    print("pre-registered fit condition (3 rungs x 2 seeds):", "met" if complete else "NOT met: no fit")
    if complete:
        import numpy as np
        x = np.log([by[k][0]["params"] for k in RUNGS]); y = [np.mean([r["val_loss_full"] for r in by[k]]) for k in RUNGS]
        b, a = np.polyfit(x, np.log(y), 1)
        print(json.dumps({"descriptive_fit": "log(loss) = a + b log(N), three sizes, no extrapolation", "a": a, "b": b,
                          "mean_loss": dict(zip(RUNGS, y)),
                          "seed_spread": {k: abs(by[k][0]["val_loss_full"] - by[k][1]["val_loss_full"]) for k in RUNGS}}, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("capacity").set_defaults(fn=cmd_capacity)
    r = sub.add_parser("run"); r.add_argument("rung", choices=list(RUNGS)); r.add_argument("seed", type=int, choices=SEEDS)
    r.add_argument("--anchor-rerun", action="store_true", help="re-train rung 124m seed 1234 under this protocol (deviation)")
    r.set_defaults(fn=cmd_run)
    sub.add_parser("eval-anchor").set_defaults(fn=cmd_eval_anchor)
    sm = sub.add_parser("summary"); sm.add_argument("--with-rerun", action="store_true",
                                                     help="use the re-trained 124m seed 1234 instead of the 21 Dec run")
    sm.set_defaults(fn=cmd_summary)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
