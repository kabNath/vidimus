"""Overnight pretraining pipeline: preflight, corpus, tokenizer, pilot, gates, run.

One file with subcommands, so a run that dies at 3am can be resumed stage by
stage from the shell without reconstructing a call graph.

    python -m research.launch.pipeline preflight
    python -m research.launch.pipeline corpus
    python -m research.launch.pipeline tokenizer
    python -m research.launch.pipeline pilot
    python -m research.launch.pipeline train
    python -m research.launch.pipeline status

Every stage writes a JSON receipt into the work directory and refuses to run if
the stage before it has no receipt. A stage that fails leaves no receipt, so
the launcher stops there rather than training on a corpus that never
downloaded.

Scientific position, stated plainly
-----------------------------------
This trains a real model on real text, which the synthetic benchmarks did not.
It is NOT Chinchilla-optimal and does not pretend to be. WikiText-103 holds
about 100M words; a 20x-parameters budget for a ~98M-parameter model would be
~2B tokens, which on this corpus means roughly 15 epochs. Heavy repetition
degrades a model and would make the result hard to interpret, so the run is
capped by epochs and by wall-clock instead, and the receipt records the actual
tokens-per-parameter ratio reached. A model trained at 5x instead of 20x is
undertrained relative to its size: that is a real, reportable result, not a
failure, provided nobody later quotes its loss as if the budget had been
optimal.

The vocabulary is 16384, not the benchmark's 50304. At ~130M corpus tokens a
50k vocabulary spends most of its embedding on tokens it will barely see. This
changes the geometry, so the measured 88,272 tok/s does NOT transfer: the model
is smaller (~98M) and the pilot measures its own throughput.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path

WORK = Path(os.environ.get("AIB_WORK", "/mnt/d/ai-assurance-bench"))
DATA = WORK / "data"
RECEIPTS = WORK / "receipts"
RUNS = WORK / "runs"
STOP_FILE = WORK / "STOP"

# --- corpus -----------------------------------------------------------------
# WikiText-103, raw. Licence verified 2026-12-21: the dataset card states CC
# BY-SA 4.0; the card's own metadata block lists cc-by-sa-3.0 and gfdl. It is
# derived from Wikipedia's verified Good and Featured articles, so CC BY-SA
# plus GFDL is consistent with Wikipedia's own terms. Attribution and
# share-alike obligations apply to anything redistributed from it; this
# pipeline does not redistribute, and publication is a separate decision.
CORPUS = {
    "name": "wikitext-103-raw-v1",
    "repo": "Salesforce/wikitext",
    "config": "wikitext-103-raw-v1",
    "licence": "CC BY-SA 4.0 (card) / CC BY-SA 3.0 + GFDL (card metadata)",
    "licence_verified_utc": "2026-12-21",
    "source": "Wikipedia Good and Featured articles",
    "homepage": "https://huggingface.co/datasets/Salesforce/wikitext",
    "attribution_required": True,
    "share_alike": True,
    "redistributed_here": False,
}
HF_API = "https://huggingface.co/api/datasets/{repo}/tree/main/{config}"
HF_FILE = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"

VOCAB_SIZE = 16384
MIN_FREE_GB = 25.0
MIN_VRAM_GB = 20.0


# ---------------------------------------------------------------------------
# receipts
# ---------------------------------------------------------------------------
def write_receipt(stage: str, payload: dict) -> Path:
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload["stage"] = stage
    payload["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    p = RECEIPTS / f"{stage}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    os.replace(tmp, p)
    return p


def read_receipt(stage: str) -> dict | None:
    p = RECEIPTS / f"{stage}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return None


def require(stage: str) -> dict:
    r = read_receipt(stage)
    if r is None:
        die(f"stage {stage!r} has no receipt in {RECEIPTS}. Run it first; the "
            f"launcher runs the stages in order.")
    return r


def die(msg: str, code: int = 1):
    print(f"\nFAIL: {msg}\n", file=sys.stderr)
    raise SystemExit(code)


def check_stop():
    if STOP_FILE.exists():
        print(f"\nSTOP file present at {STOP_FILE}; stopping cleanly.")
        raise SystemExit(0)


# ---------------------------------------------------------------------------
# 1. preflight
# ---------------------------------------------------------------------------
def cmd_preflight(args) -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    out: dict = {"work_dir": str(WORK)}
    problems: list[str] = []

    usage = shutil.disk_usage(WORK)
    free_gb = usage.free / 1e9
    out["disk_free_gb"] = round(free_gb, 2)
    out["disk_total_gb"] = round(usage.total / 1e9, 2)
    if free_gb < MIN_FREE_GB:
        problems.append(
            f"only {free_gb:.1f} GB free on {WORK}; need {MIN_FREE_GB} GB for "
            f"the corpus, tokenised shards and checkpoints")

    try:
        import torch
    except ImportError:
        die("torch is not importable. Activate the Project 1 environment first.")

    out["torch"] = torch.__version__
    out["cuda_available"] = torch.cuda.is_available()
    if not torch.cuda.is_available():
        problems.append("CUDA is not available; this pipeline will not train "
                        "a 98M model on CPU in a night")
    else:
        pr = torch.cuda.get_device_properties(0)
        vram = pr.total_memory / 1e9
        out.update({"device": pr.name, "vram_gb": round(vram, 2),
                    "capability": f"sm_{pr.major}{pr.minor}",
                    "bf16": torch.cuda.is_bf16_supported()})
        if vram < MIN_VRAM_GB:
            problems.append(f"{vram:.1f} GB VRAM; need about {MIN_VRAM_GB}")
        if not torch.cuda.is_bf16_supported():
            problems.append("bf16 not supported; the configs assume bf16 autocast")
        # Is anything else already using the card? An overnight run that OOMs
        # at 4am because a classmate started a job is a wasted night.
        free_b, total_b = torch.cuda.mem_get_info()
        out["vram_free_gb"] = round(free_b / 1e9, 2)
        if free_b / total_b < 0.8:
            problems.append(
                f"only {free_b/1e9:.1f} of {total_b/1e9:.1f} GB VRAM is free; "
                f"another process is using the GPU")

    out["problems"] = problems
    print(json.dumps(out, indent=2))
    if problems:
        die("preflight failed:\n  - " + "\n  - ".join(problems))
    write_receipt("preflight", out)
    print("\npreflight OK")
    return 0


# ---------------------------------------------------------------------------
# 2. corpus
# ---------------------------------------------------------------------------
def _http_json(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": "ai-assurance-bench"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _download(url: str, dest: Path, timeout: int = 600) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "ai-assurance-bench"})
    h = hashlib.sha256()
    n = 0
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as fh:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            h.update(chunk)
            n += len(chunk)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dest)
    return {"bytes": n, "sha256": h.hexdigest(),
            "seconds": round(time.perf_counter() - t0, 1)}


def cmd_corpus(args) -> int:
    require("preflight")
    check_stop()
    DATA.mkdir(parents=True, exist_ok=True)
    raw_dir = DATA / CORPUS["name"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    # List the parquet shards from the public API rather than guessing names.
    # Shard naming changes between dataset revisions; a guessed name that 404s
    # at 1am is a wasted night.
    try:
        tree = _http_json(HF_API.format(**CORPUS))
        files = sorted(e["path"] for e in tree
                       if e.get("type") == "file" and e["path"].endswith(".parquet"))
    except (urllib.error.URLError, urllib.error.HTTPError, KeyError, TimeoutError) as e:
        die(f"could not list corpus files ({type(e).__name__}: {e}).\n"
            f"  Check the server reaches huggingface.co, then re-run this "
            f"stage. Nothing else has been touched.")
    if not files:
        die(f"the API listed no parquet files under {CORPUS['config']}")

    print(f"corpus: {len(files)} shard(s)")
    downloaded = []
    for path in files:
        dest = raw_dir / Path(path).name
        if dest.exists() and dest.stat().st_size > 0:
            digest = hashlib.sha256(dest.read_bytes()).hexdigest()
            print(f"  have {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
            downloaded.append({"path": str(dest), "bytes": dest.stat().st_size,
                               "sha256": digest, "cached": True})
            continue
        print(f"  downloading {path} ...", flush=True)
        try:
            info = _download(HF_FILE.format(repo=CORPUS["repo"], path=path), dest)
        except Exception as e:                      # noqa: BLE001 - report and stop
            die(f"download of {path} failed ({type(e).__name__}: {e}). "
                f"Re-run this stage; completed shards are cached.")
        info["path"] = str(dest)
        info["cached"] = False
        print(f"    {info['bytes']/1e6:.1f} MB in {info['seconds']}s")
        downloaded.append(info)

    # Extract text. pyarrow reads the parquet; the text column is "text".
    try:
        import pyarrow.parquet as pq
    except ImportError:
        die("pyarrow is needed to read the corpus shards. It is in "
            "research/env/requirements-project1.txt; install it in this "
            "environment and re-run.")

    train_txt = DATA / "train.txt"
    val_txt = DATA / "val.txt"
    counts = {"train": 0, "validation": 0, "test": 0}
    chars = {"train": 0, "validation": 0, "test": 0}
    handles = {"train": open(train_txt, "w", encoding="utf-8"),
               "validation": open(val_txt, "w", encoding="utf-8")}
    try:
        for entry in downloaded:
            p = Path(entry["path"])
            split = ("validation" if "valid" in p.name
                     else "test" if "test" in p.name else "train")
            if split == "test":
                # The test split is sealed and never opened by this pipeline.
                # Counting its rows would already be a form of looking.
                counts["test"] += 1
                continue
            table = pq.read_table(p, columns=["text"])
            for value in table.column("text").to_pylist():
                if not value or not value.strip():
                    continue
                handles[split].write(value if value.endswith("\n") else value + "\n")
                counts[split] += 1
                chars[split] += len(value)
    finally:
        for fh in handles.values():
            fh.flush()
            os.fsync(fh.fileno())
            fh.close()

    if chars["train"] < 100_000_000:
        die(f"train text is only {chars['train']/1e6:.1f} MB; expected ~500 MB "
            f"for {CORPUS['name']}. Refusing to continue on a truncated corpus.")

    manifest = {
        "corpus": CORPUS,
        "shards": downloaded,
        "documents": counts,
        "characters": chars,
        "train_text": str(train_txt),
        "val_text": str(val_txt),
        "train_text_sha256": hashlib.sha256(train_txt.read_bytes()).hexdigest(),
        "test_split": "present in shards, never read by this pipeline",
    }
    man_path = DATA / "corpus.manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2))
    print(f"\n  train: {counts['train']:,} docs, {chars['train']/1e6:.1f} MB")
    print(f"  val  : {counts['validation']:,} docs, {chars['validation']/1e6:.1f} MB")
    print(f"  licence: {CORPUS['licence']}")
    write_receipt("corpus", {"manifest": str(man_path), **
                             {k: v for k, v in manifest.items() if k != "shards"}})
    print("\ncorpus OK")
    return 0


# ---------------------------------------------------------------------------
# 3. tokenizer
# ---------------------------------------------------------------------------
def cmd_tokenizer(args) -> int:
    rec = require("corpus")
    check_stop()
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    train_txt = Path(rec["train_text"])
    out_path = DATA / f"tokenizer-{VOCAB_SIZE}.json"

    # Trained in Rust. Our own Python BPE is the reference implementation and
    # is checked against this one below, but it cannot TRAIN a vocabulary this
    # size: measured here, it did not finish a 2000-token vocabulary on 20k
    # words in ten minutes. Training the tokenizer in Python would consume the
    # night on its own.
    print(f"training a {VOCAB_SIZE}-token byte-level BPE on {train_txt.name} ...",
          flush=True)
    t0 = time.perf_counter()
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE, show_progress=False,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train([str(train_txt)], trainer)
    tok.save(str(out_path))
    train_s = time.perf_counter() - t0
    print(f"  trained in {train_s:.1f}s -> {out_path.name}")

    enc = tok.encode if hasattr(tok, "encode") else tok.compile().encode
    dec = tok.decode if hasattr(tok, "decode") else tok.compile().decode

    # Losslessness on real text, not on a fixture.
    sample = train_txt.read_text(encoding="utf-8")[:200_000]
    ids = enc(sample).ids
    back = dec(ids)
    lossless = back == sample
    fertility = len(ids) / max(1, len(sample.split()))

    probes = ["the", " the", "Wikipedia", " 1994", "\n\n", "  ", "caf\u00e9",
              "\u4e2d\u6587", "unlikelyquux"]
    probe_rt = all(dec(enc(p).ids) == p for p in probes)

    out = {
        "tokenizer": str(out_path),
        "vocab_size": tok.get_vocab_size(),
        "train_seconds": round(train_s, 1),
        "lossless_on_200k_chars": lossless,
        "probe_round_trip": probe_rt,
        "fertility_tokens_per_word": round(fertility, 3),
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "trained_by": "huggingface tokenizers (Rust)",
        "why_not_our_python_bpe": (
            "measured: our pure-Python trainer did not finish a 2000-token "
            "vocabulary on 20k words within 600s. It remains the reference "
            "implementation for merge application, checked by "
            "research/tests/test_bpe_reference_conformance.py."),
    }
    print(json.dumps(out, indent=2))
    problems = []
    if not lossless:
        problems.append("tokenizer is not lossless on real text")
    if not probe_rt:
        problems.append("a probe string did not survive a round trip")
    if not (1.0 <= fertility <= 3.0):
        problems.append(f"fertility {fertility:.2f} tokens/word is outside "
                        f"1.0-3.0; the vocabulary is probably wrong")
    if problems:
        die("tokenizer gate failed:\n  - " + "\n  - ".join(problems))

    # Tokenise both splits to uint16 (vocab < 65536, checked).
    import numpy as np
    assert tok.get_vocab_size() < 65536
    for split, src in (("train", Path(rec["train_text"])),
                       ("val", Path(rec["val_text"]))):
        dest = DATA / f"{split}-{VOCAB_SIZE}.bin"
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  have {dest.name}")
            continue
        print(f"  tokenising {split} ...", flush=True)
        t1 = time.perf_counter()
        total = 0
        with open(dest.with_suffix(".part"), "wb") as fh, \
             open(src, encoding="utf-8") as text:
            buf: list[str] = []
            for line in text:
                buf.append(line)
                if len(buf) >= 20_000:
                    arr = np.fromiter(
                        (i for e in tok.encode_batch(buf) for i in e.ids),
                        dtype=np.uint16)
                    arr.tofile(fh)
                    total += arr.size
                    buf = []
            if buf:
                arr = np.fromiter(
                    (i for e in tok.encode_batch(buf) for i in e.ids),
                    dtype=np.uint16)
                arr.tofile(fh)
                total += arr.size
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(dest.with_suffix(".part"), dest)
        out[f"{split}_tokens"] = total
        print(f"    {total:,} tokens in {time.perf_counter()-t1:.1f}s")

    out.setdefault("train_tokens", (DATA / f"train-{VOCAB_SIZE}.bin").stat().st_size // 2)
    out.setdefault("val_tokens", (DATA / f"val-{VOCAB_SIZE}.bin").stat().st_size // 2)
    out["train_bin"] = str(DATA / f"train-{VOCAB_SIZE}.bin")
    out["val_bin"] = str(DATA / f"val-{VOCAB_SIZE}.bin")
    write_receipt("tokenizer", out)
    print("\ntokenizer OK")
    return 0


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def build_model(vocab: int, context: int, layers: int, d_model: int, heads: int):
    import importlib.util
    bench = Path(__file__).resolve().parents[1] / "benchmark" / "gpu_smoke_test.py"
    spec = importlib.util.spec_from_file_location("gpu_smoke_test", bench)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    preset = mod.Preset(n_layer=layers, n_head=heads, n_embd=d_model,
                        block_size=context, vocab_size=vocab)
    return mod.TinyGPT(preset), preset


GEOMETRY = dict(layers=12, d_model=768, heads=12, context=1024)


# ---------------------------------------------------------------------------
# 4 + 5. pilot and gates
# ---------------------------------------------------------------------------
def cmd_pilot(args) -> int:
    rec = require("tokenizer")
    check_stop()
    import math

    import numpy as np
    import torch

    from research.pretrain.trainer import (TokenStream, evaluate,
                                           load_checkpoint, save_checkpoint,
                                           train)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = RUNS / "pilot"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    vocab = rec["vocab_size"]
    model, preset = build_model(vocab, **GEOMETRY)
    model = model.to(dev).train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"pilot: {n_params/1e6:.2f}M parameters, vocab {vocab}, "
          f"context {GEOMETRY['context']}, device {dev}")

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95),
                            weight_decay=0.1)
    bs = args.batch_size
    tr = TokenStream(Path(rec["train_bin"]), GEOMETRY["context"], bs, 1234, "train")
    va = TokenStream(Path(rec["val_bin"]), GEOMETRY["context"], bs, 1234, "val")
    ac = torch.bfloat16 if dev.type == "cuda" else None

    results: dict = {"params": n_params, "vocab": vocab, "batch_size": bs,
                     "device": str(dev)}
    problems: list[str] = []

    # Gate 1: an untrained model's loss must be about ln(vocab).
    base = evaluate(model, va, dev, batches=5, autocast_dtype=ac)
    ln_v = math.log(vocab)
    results["initial_val_loss"] = base["val_loss"]
    results["ln_vocab"] = round(ln_v, 4)
    if abs(base["val_loss"] - ln_v) > 0.5:
        problems.append(
            f"untrained loss {base['val_loss']:.3f} is not near ln(V)={ln_v:.3f}; "
            f"initialisation or the data pipeline is wrong")

    # Gate 2: the loss must fall on real text.
    t0 = time.perf_counter()
    state, log = train(
        model=model, optimizer=opt, train_stream=tr, val_stream=va, device=dev,
        total_steps=args.steps, grad_accum=args.grad_accum, lr_peak=6e-4,
        warmup_steps=max(1, args.steps // 10), lr_min_ratio=0.1, grad_clip=1.0,
        eval_every=max(1, args.steps // 4), eval_batches=5,
        checkpoint_every=max(1, args.steps // 2), out_dir=out_dir,
        config={"geometry": GEOMETRY, "vocab": vocab},
        backend={"mode": "performance"}, autocast_dtype=ac)
    pilot_s = time.perf_counter() - t0
    tokens = state.tokens_seen
    results["pilot_seconds"] = round(pilot_s, 1)
    results["tokens_per_second"] = round(tokens / pilot_s)
    results["final_train_loss"] = log[-1]["train_loss"]
    evals = [e for e in log if "val_loss" in e]
    results["val_losses"] = [e["val_loss"] for e in evals]

    if not evals:
        problems.append("no validation happened during the pilot")
    else:
        if evals[-1]["val_loss"] >= base["val_loss"]:
            problems.append(
                f"validation loss did not improve: {base['val_loss']:.3f} -> "
                f"{evals[-1]['val_loss']:.3f}. The model is not learning from "
                f"this corpus.")
    if not all(math.isfinite(e["train_loss"]) for e in log):
        problems.append("a non-finite training loss appeared")
    if any(e["grad_norm"] > 1e4 for e in log):
        problems.append("gradient norm exceeded 1e4; unstable")

    # Gate 3: checkpoint restores, data position included.
    ck = out_dir / "checkpoint.pt"
    if not ck.exists():
        problems.append("the pilot wrote no checkpoint")
    else:
        m2, _ = build_model(vocab, **GEOMETRY)
        m2 = m2.to(dev)
        o2 = torch.optim.AdamW(m2.parameters(), lr=6e-4)
        s2 = TokenStream(Path(rec["train_bin"]), GEOMETRY["context"], bs, 1234, "train")
        st = load_checkpoint(ck, model=m2, optimizer=o2, stream=s2, device=dev)
        results["checkpoint_step"] = st.step
        results["checkpoint_mb"] = round(ck.stat().st_size / 1e6, 1)
        same = all(torch.equal(a, b) for a, b in
                   zip(model.state_dict().values(), m2.state_dict().values())) \
            if st.step == state.step else None
        results["weights_identical_after_reload"] = same
        if s2.state_dict()["position"] <= 0:
            problems.append("the restored data position is zero; a resumed run "
                            "would re-read tokens the model has already seen")

    # Gate 4: deterministic replay, under deterministic algorithms.
    det = _deterministic_replay(ck, rec, vocab, bs, dev, ac) if ck.exists() else None
    results["deterministic_replay"] = det
    if det is not None and det.get("max_abs_delta") not in (0.0, None):
        problems.append(
            f"deterministic replay differed by {det['max_abs_delta']:.3e}; "
            f"reproducibility mode is not reproducing")

    results["problems"] = problems
    print(json.dumps(results, indent=2, default=str))
    if problems:
        die("pilot gates failed:\n  - " + "\n  - ".join(problems))
    write_receipt("pilot", results)
    print("\npilot OK -- all gates passed")
    return 0


def _deterministic_replay(ck: Path, rec: dict, vocab: int, bs: int, dev,
                          ac) -> dict:
    """Replay the same steps twice from one checkpoint under deterministic
    algorithms. Tolerance is exactly zero: that is the point of the mode."""
    import torch

    from research.pretrain.trainer import TokenStream, load_checkpoint
    from research.pretrain.trainer import _loss as loss_fn

    env_ok = os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8", ":16:8")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        runs = []
        for _ in range(2):
            m, _ = build_model(vocab, **GEOMETRY)
            m = m.to(dev).train()
            o = torch.optim.AdamW(m.parameters(), lr=6e-4)
            s = TokenStream(Path(rec["train_bin"]), GEOMETRY["context"], bs,
                            1234, "train")
            load_checkpoint(ck, model=m, optimizer=o, stream=s, device=dev)
            losses = []
            for _ in range(3):
                x, y = s.next_batch(dev)
                if ac is not None:
                    with torch.autocast(dev.type, dtype=ac):
                        l = loss_fn(m, x, y)
                else:
                    l = loss_fn(m, x, y)
                l.backward()
                o.step(); o.zero_grad(set_to_none=True)
                losses.append(l.item())
            runs.append(losses)
        delta = max(abs(a - b) for a, b in zip(*runs))
        return {"losses_a": runs[0], "losses_b": runs[1],
                "max_abs_delta": delta, "tolerance": 0.0,
                "cublas_workspace_config_set": env_ok,
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    finally:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = True


# ---------------------------------------------------------------------------
# 6 + 7. the overnight run
# ---------------------------------------------------------------------------
def cmd_train(args) -> int:
    pilot = require("pilot")
    tok = require("tokenizer")
    corpus = require("corpus")
    check_stop()
    import math

    import torch

    from research.pretrain.attest import attested_pretraining_run, finalise
    from research.pretrain.trainer import (TokenStream, TrainState,
                                           load_checkpoint, save_checkpoint,
                                           train)
    from research.adapt.pipeline import ensure_signing_key

    kp, _ = ensure_signing_key()      # before any GPU time: a key made during the run identifies nobody
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = tok["vocab_size"]
    train_tokens = int(tok["train_tokens"])
    bs = pilot["batch_size"]
    measured_tps = float(pilot["tokens_per_second"])

    model, _ = build_model(vocab, **GEOMETRY)
    model = model.to(dev).train()
    n_params = sum(p.numel() for p in model.parameters())

    # Budget: the smallest of what the corpus supports without heavy
    # repetition, what the clock allows, and Chinchilla. Whichever binds is
    # recorded, so the receipt says why the run is the length it is.
    by_epochs = train_tokens * args.max_epochs
    by_clock = int(measured_tps * args.max_hours * 3600 * 0.9)   # 10% margin
    by_chinchilla = 20 * n_params
    budget = min(by_epochs, by_clock, by_chinchilla)
    binding = min([("epochs", by_epochs), ("clock", by_clock),
                   ("chinchilla", by_chinchilla)], key=lambda kv: kv[1])[0]

    tokens_per_step = bs * args.grad_accum * GEOMETRY["context"]
    total_steps = max(1, budget // tokens_per_step)
    ratio = budget / n_params

    plan = {
        "params": n_params, "vocab": vocab, "geometry": GEOMETRY,
        "corpus_train_tokens": train_tokens,
        "budget_tokens": budget, "binding_constraint": binding,
        "by_epochs": by_epochs, "by_clock": by_clock,
        "by_chinchilla": by_chinchilla,
        "epochs": round(budget / train_tokens, 2),
        "tokens_per_parameter": round(ratio, 2),
        "total_steps": total_steps, "tokens_per_step": tokens_per_step,
        "estimated_hours": round(budget / measured_tps / 3600, 2),
        "max_hours": args.max_hours,
        "undertrained_vs_chinchilla": ratio < 20,
    }
    print(json.dumps(plan, indent=2))
    if ratio < 20:
        print(f"\n  NOTE: {ratio:.1f} tokens per parameter, against the "
              f"Chinchilla-optimal 20. This model will be undertrained for its "
              f"size. That is a reportable result; it is not an optimal run, "
              f"and its loss must not be quoted as if it were.")

    run_dir = RUNS / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95),
                            weight_decay=0.1)
    tr = TokenStream(Path(tok["train_bin"]), GEOMETRY["context"], bs, args.seed, "train")
    va = TokenStream(Path(tok["val_bin"]), GEOMETRY["context"], bs, args.seed, "val")
    state = TrainState()

    resume_from = args.resume or (
        str(RUNS / "latest" / "checkpoint.pt")
        if (RUNS / "latest" / "checkpoint.pt").exists() else None)
    if resume_from and Path(resume_from).exists():
        state = load_checkpoint(Path(resume_from), model=model, optimizer=opt,
                               stream=tr, device=dev)
        print(f"  resumed from {resume_from} at step {state.step}, "
              f"{state.tokens_seen:,} tokens seen")
        run_dir = Path(resume_from).parent

    run_dir.mkdir(parents=True, exist_ok=True)
    latest = RUNS / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(run_dir, target_is_directory=True)
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2))

    backend = {"mode": "performance", "deterministic_algorithms": False,
               "note": "the overnight run is performance mode; reproducibility "
                       "was verified separately by the pilot's gate 4"}
    deadline = time.time() + args.max_hours * 3600

    with attested_pretraining_run(
            name=f"wikitext103-{n_params//10**6}m",
            master_seed=args.seed,
            config_params={**plan, "corpus": corpus.get("corpus", {})},
            root=RUNS / "records",
            corpus_manifest=Path(corpus["manifest"])) as run:
        remaining = total_steps - state.step
        while state.step < total_steps:
            if STOP_FILE.exists():
                print(f"\nSTOP file present; checkpointing and stopping at "
                      f"step {state.step}.")
                break
            if time.time() > deadline:
                print(f"\nmax runtime {args.max_hours}h reached at step "
                      f"{state.step}; checkpointing and stopping.")
                break
            chunk = min(args.checkpoint_every, total_steps - state.step)
            state, _ = train(
                model=model, optimizer=opt, train_stream=tr, val_stream=va,
                device=dev, total_steps=state.step + chunk,
                grad_accum=args.grad_accum, lr_peak=6e-4,
                warmup_steps=max(1, total_steps // 100), lr_min_ratio=0.1,
                grad_clip=1.0, eval_every=args.eval_every, eval_batches=20,
                checkpoint_every=args.checkpoint_every, out_dir=run_dir,
                config=plan, backend=backend, state=state, autocast_dtype=torch.bfloat16)
            save_checkpoint(run_dir / "checkpoint.pt", model=model,
                            optimizer=opt, stream=tr, state=state,
                            config=plan, backend=backend)
            print(f"  step {state.step}/{total_steps}  "
                  f"{state.tokens_seen:,} tokens  "
                  f"{state.wall_seconds/3600:.2f}h", flush=True)

    final = {"steps_completed": state.step, "target_steps": total_steps,
             "tokens_seen": state.tokens_seen, "best_val_loss": state.best_val_loss,
             "wall_hours": round(state.wall_seconds / 3600, 3),
             "stopped_early": state.step < total_steps,
             "plan": plan}
    rec = finalise(run, kp, checkpoint=run_dir / "checkpoint.pt",
                   metrics_log=run_dir / "metrics.jsonl",
                   corpus_manifest=Path(corpus["manifest"]),
                   final_metrics=final, backend=backend)
    (run_dir / "record.signed.json").write_text(json.dumps(rec, indent=2))
    write_receipt("train", {**final, "run_dir": str(run_dir)})
    print(f"\ntrain finished: step {state.step}/{total_steps}, "
          f"best val loss {state.best_val_loss:.4f}")
    print(f"  run dir: {run_dir}")
    return 0


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------
def cmd_status(args) -> int:
    print(f"work dir : {WORK}")
    print(f"STOP file: {'PRESENT -- runs will stop' if STOP_FILE.exists() else 'absent'}")
    for stage in ("preflight", "corpus", "tokenizer", "pilot", "train"):
        r = read_receipt(stage)
        print(f"  {stage:10s} {'OK  ' + r.get('written_utc', '') if r else 'not done'}")
    latest = RUNS / "latest"
    if latest.exists():
        m = latest / "metrics.jsonl"
        if m.exists():
            lines = m.read_text().strip().split("\n")
            print(f"\nlatest run: {latest.resolve().name}, {len(lines)} logged steps")
            last = json.loads(lines[-1])
            print(f"  step {last['step']}, train loss {last['train_loss']:.4f}, "
                  f"{last['tokens_seen']:,} tokens")
            vals = [json.loads(x) for x in lines if '"val_loss"' in x]
            if vals:
                print(f"  last val loss {vals[-1]['val_loss']:.4f} "
                      f"(perplexity {vals[-1].get('val_perplexity', float('nan')):.1f})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight").set_defaults(fn=cmd_preflight)
    sub.add_parser("corpus").set_defaults(fn=cmd_corpus)
    sub.add_parser("tokenizer").set_defaults(fn=cmd_tokenizer)
    sub.add_parser("status").set_defaults(fn=cmd_status)

    p = sub.add_parser("pilot")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--grad-accum", type=int, default=2)
    p.set_defaults(fn=cmd_pilot)

    t = sub.add_parser("train")
    t.add_argument("--max-hours", type=float, default=8.0)
    t.add_argument("--max-epochs", type=float, default=4.0)
    t.add_argument("--grad-accum", type=int, default=8)
    t.add_argument("--eval-every", type=int, default=200)
    t.add_argument("--checkpoint-every", type=int, default=200)
    t.add_argument("--seed", type=int, default=1234)
    t.add_argument("--resume", type=str, default=None)
    t.set_defaults(fn=cmd_train)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
