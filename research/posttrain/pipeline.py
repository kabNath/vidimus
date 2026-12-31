"""Post-training evaluation pipeline: verify, inspect, evaluate, generate,
plot, export, document, attest.

    python -m research.posttrain.pipeline all --run-dir /mnt/d/.../runs/<stamp>

Stages write receipts into <run-dir>/posttrain/ and refuse to run without the
receipt of the stage before. Nothing writes to the original run artefacts: the
checkpoint, metrics log, tokenizer and corpus files are opened read-only and
everything new lands under posttrain/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from research.safe_load import load_checkpoint

WORK = Path(os.environ.get("AIB_WORK", "/mnt/d/ai-assurance-bench"))


def die(msg: str, code: int = 1):
    print(f"\nFAIL: {msg}\n", file=sys.stderr)
    raise SystemExit(code)


def receipts_dir(run_dir: Path) -> Path:
    d = Path(run_dir) / "posttrain"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_receipt(run_dir: Path, stage: str, payload: dict) -> Path:
    payload = dict(payload)
    payload["stage"] = stage
    payload["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    p = receipts_dir(run_dir) / f"{stage}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    os.replace(tmp, p)
    return p


def read_receipt(run_dir: Path, stage: str) -> dict | None:
    p = receipts_dir(run_dir) / f"{stage}.json"
    return json.loads(p.read_text()) if p.exists() else None


def require(run_dir: Path, stage: str) -> dict:
    r = read_receipt(run_dir, stage)
    if r is None:
        die(f"stage {stage!r} has not run for {run_dir}")
    return r


def build_model_from_config(cfg: dict, vocab: int):
    """Rebuild TinyGPT from the plan stored in the checkpoint."""
    import importlib.util
    bench = Path(__file__).resolve().parents[1] / "benchmark" / "gpu_smoke_test.py"
    spec = importlib.util.spec_from_file_location("gpu_smoke_test", bench)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    g = cfg.get("geometry") or {}
    preset = mod.Preset(n_layer=g.get("layers", 12), n_head=g.get("heads", 12),
                        n_embd=g.get("d_model", 768),
                        block_size=g.get("context", 1024), vocab_size=vocab)
    return mod.TinyGPT(preset), preset


# ---------------------------------------------------------------------------
UNSIGNED_VERDICT = "UNSIGNED: no signed record; integrity rests on the expected SHA-256 alone"


def _verify_unsigned(args, run_dir: Path, inspect_checkpoint) -> int:
    """A run with no signed record (signing is blocked by decision D11). Allowed only against an expected digest given on
    the command line, and recorded as unsigned everywhere downstream: the card shows the verdict, nothing claims a signature."""
    if not args.checkpoint_sha256:
        die("--allow-unsigned needs --checkpoint-sha256: without a record, the expected digest is the only integrity check")
    ck = run_dir / "checkpoint.pt"
    insp = inspect_checkpoint(ck, expected_sha256=args.checkpoint_sha256) if ck.exists() else {"error": f"no checkpoint at {ck}"}
    if insp.get("sha256_matches_expected") is not True:
        die(f"the checkpoint does not match the expected digest: {insp.get('sha256')} != {args.checkpoint_sha256}")
    if insp.get("model", {}).get("all_finite") is False:
        die(f"the checkpoint holds non-finite weights: {insp['model']['non_finite_tensors']}")
    prov = {"verdict": UNSIGNED_VERDICT, "signed": False,
            "integrity": {"integrity_ok": True, "basis": "expected sha256 given on the command line", "problems": []},
            "identity": {"identity_established": False, "anchor": None,
                         "explanation": "No record was signed (decision D11). Nothing attributes this checkpoint to anyone."}}
    out = {"record": None, "provenance": prov, "artefacts": {"all_present": True, "problems": [], "note": "no record"},
           "checkpoint": insp}
    print(json.dumps({"verdict": prov["verdict"], "checkpoint_sha256": insp.get("sha256"),
                      "parameters": insp.get("model", {}).get("parameters")}, indent=2))
    write_receipt(run_dir, "verify", out)
    print("\nverify OK (UNSIGNED)")
    return 0


def cmd_verify(args) -> int:
    from research.posttrain.verify import (classify_key_provenance,
                                           inspect_checkpoint,
                                           verify_artefact_digests)
    run_dir = Path(args.run_dir)
    rec_path = run_dir / "record.signed.json"
    if not rec_path.exists() and getattr(args, "allow_unsigned", False):
        return _verify_unsigned(args, run_dir, inspect_checkpoint)
    if not rec_path.exists():
        die(f"no signed record at {rec_path}")
    record = json.loads(rec_path.read_text())

    prov = classify_key_provenance(record, Path(args.trusted_keys)
                                   if args.trusted_keys else None)
    arte = verify_artefact_digests(record, run_dir)
    ck = run_dir / "checkpoint.pt"
    insp = inspect_checkpoint(ck, expected_sha256=args.checkpoint_sha256) \
        if ck.exists() else {"error": f"no checkpoint at {ck}"}

    out = {"record": str(rec_path), "provenance": prov, "artefacts": arte,
           "checkpoint": insp}
    print(json.dumps({
        "verdict": prov["verdict"],
        "integrity_ok": prov["integrity"]["integrity_ok"],
        "identity_established": prov["identity"]["identity_established"],
        "identity_anchor": prov["identity"]["anchor"],
        "artefacts_all_present": arte["all_present"],
        "checkpoint_sha256": insp.get("sha256"),
        "checkpoint_sha256_matches": insp.get("sha256_matches_expected"),
        "parameters": insp.get("model", {}).get("parameters"),
        "all_finite": insp.get("model", {}).get("all_finite"),
        "step": (insp.get("train_state") or {}).get("step"),
    }, indent=2))

    if not prov["integrity"]["integrity_ok"]:
        die("the record does not verify: " +
            "; ".join(prov["integrity"]["problems"]))
    if not arte["all_present"]:
        print("\nWARNING: " + "; ".join(arte["problems"]), file=sys.stderr)
    if insp.get("model", {}).get("all_finite") is False:
        die(f"the checkpoint holds non-finite weights: "
            f"{insp['model']['non_finite_tensors']}")
    if not prov["identity"]["identity_established"]:
        print("\nNOTE: the record is intact but UNATTRIBUTED. "
              + prov["identity"].get("explanation", ""), file=sys.stderr)

    write_receipt(run_dir, "verify", out)
    print("\nverify OK")
    return 0


def cmd_evaluate(args) -> int:
    rec = require(Path(args.run_dir), "verify")
    import torch

    from research.posttrain.evaluate import (evaluate_perplexity, ngram_overlap,
                                             read_parquet_text, tokenise_text,
                                             tokenizer_provenance)
    run_dir = Path(args.run_dir)
    data = Path(args.data_dir)
    insp = rec["checkpoint"]
    cfg = insp.get("config") or {}
    vocab = cfg.get("vocab") or 16384
    context = (cfg.get("geometry") or {}).get("context", 1024)

    test_parquet = next(iter(sorted(
        (data / "wikitext-103-raw-v1").glob("test-*.parquet"))), None)
    if test_parquet is None:
        die(f"no test shard under {data/'wikitext-103-raw-v1'}")
    tok_path = data / f"tokenizer-{vocab}.json"
    if not tok_path.exists():
        die(f"no tokenizer at {tok_path}")

    print(f"reading the official test split: {test_parquet.name}")
    test_text = read_parquet_text(test_parquet)
    print(f"  {len(test_text)/1e6:.2f} MB of text")
    ids = tokenise_text(tok_path, test_text)
    print(f"  {len(ids):,} tokens")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preset = build_model_from_config(cfg, vocab)
    ck = load_checkpoint(run_dir / "checkpoint.pt")
    model.load_state_dict(ck["model"])
    model = model.to(dev).eval()

    ppl = evaluate_perplexity(model=model, token_ids=ids, context=context,
                              device=dev, batch_size=args.batch_size,
                              autocast_dtype=(torch.bfloat16
                                              if dev.type == "cuda" else None))
    print(json.dumps(ppl, indent=2))

    contam = {}
    train_txt = data / "train.txt"
    if train_txt.exists() and not args.skip_contamination:
        print("\nmeasuring 13-gram overlap between test and train ...",
              flush=True)
        contam = ngram_overlap(test_text, train_txt.read_text(encoding="utf-8"))
        print(json.dumps(contam, indent=2))
    else:
        contam = {"skipped": True,
                  "why": "train.txt absent" if not train_txt.exists()
                         else "--skip-contamination"}

    tok_receipt = {}
    tr = WORK / "receipts" / "tokenizer.json"
    if tr.exists():
        tok_receipt = json.loads(tr.read_text())

    out = {"test_shard": str(test_parquet), "perplexity": ppl,
           "contamination": contam,
           "tokenizer": tokenizer_provenance(tok_receipt),
           "device": str(dev)}
    write_receipt(run_dir, "evaluate", out)
    print("\nevaluate OK")
    return 0


def cmd_generate(args) -> int:
    rec = require(Path(args.run_dir), "verify")
    import torch

    from research.posttrain.evaluate import GENERATION_SUITE, generate
    run_dir = Path(args.run_dir)
    data = Path(args.data_dir)
    cfg = rec["checkpoint"].get("config") or {}
    vocab = cfg.get("vocab") or 16384
    context = (cfg.get("geometry") or {}).get("context", 1024)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = build_model_from_config(cfg, vocab)
    ck = load_checkpoint(run_dir / "checkpoint.pt")
    model.load_state_dict(ck["model"])
    model = model.to(dev).eval()
    tok_path = data / f"tokenizer-{vocab}.json"

    results = []
    for spec in GENERATION_SUITE:
        kw = dict(spec)
        strategy = kw.pop("strategy")
        print(f"  {strategy:7s} {kw}", flush=True)
        r = generate(model=model, tokenizer_path=tok_path, device=dev,
                     strategy=strategy, context=context,
                     max_new_tokens=args.max_new_tokens,
                     autocast_dtype=(torch.bfloat16 if dev.type == "cuda"
                                     else None), **kw)
        results.append(r)

    # Reproducibility: the same seed and settings must give the same tokens.
    repeat = generate(model=model, tokenizer_path=tok_path, device=dev,
                      prompt=GENERATION_SUITE[1]["prompt"], strategy="sample",
                      temperature=0.8, top_k=40, seed=1234,
                      max_new_tokens=args.max_new_tokens, context=context,
                      autocast_dtype=(torch.bfloat16 if dev.type == "cuda"
                                      else None))
    reproducible = repeat["generated_token_ids"] == results[1]["generated_token_ids"]

    out = {"samples": results, "reproducible_same_seed": reproducible,
           "note": ("Qualitative outputs are kept whatever their quality, "
                    "including failures. At 4.96 tokens per parameter this "
                    "model is undertrained and its generations are expected "
                    "to be weak; discarding the poor ones would misrepresent "
                    "it.")}
    (receipts_dir(run_dir) / "generations.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n  reproducible under the same seed: {reproducible}")
    write_receipt(run_dir, "generate",
                  {"samples": len(results),
                   "reproducible_same_seed": reproducible,
                   "file": str(receipts_dir(run_dir) / "generations.json")})
    print("generate OK")
    return 0


def cmd_plots(args) -> int:
    from research.posttrain.plots import (load_metrics, summarise_metrics,
                                          training_figure)
    run_dir = Path(args.run_dir)
    mf = run_dir / "metrics.jsonl"
    if not mf.exists():
        die(f"no metrics log at {mf}")
    metrics = load_metrics(mf)
    plan = {}
    pf = run_dir / "plan.json"
    if pf.exists():
        plan = json.loads(pf.read_text())
    fig = training_figure(metrics, receipts_dir(run_dir) / "training_diagnostics.png",
                          plan=plan)
    summary = summarise_metrics(metrics)
    print(json.dumps({**{k: v for k, v in fig.items() if k != "caption"},
                      "summary": summary}, indent=2, default=str))
    write_receipt(run_dir, "plots", {"figure": fig, "summary": summary})
    print("\nplots OK")
    return 0


def cmd_export(args) -> int:
    rec = require(Path(args.run_dir), "verify")
    import torch

    from research.posttrain.export import export_model, verify_logits
    run_dir = Path(args.run_dir)
    data = Path(args.data_dir)
    cfg = rec["checkpoint"].get("config") or {}
    vocab = cfg.get("vocab") or 16384

    model, preset = build_model_from_config(cfg, vocab)
    ck = load_checkpoint(run_dir / "checkpoint.pt")
    model.load_state_dict(ck["model"])
    model = model.eval()

    out_dir = receipts_dir(run_dir) / "hf_export"
    info = export_model(model, preset, out_dir,
                        tokenizer_path=data / f"tokenizer-{vocab}.json",
                        vocab_size=vocab)
    print(json.dumps(info, indent=2))

    # Real tokens for the comparison, not random ids.
    val_bin = data / f"val-{vocab}.bin"
    if val_bin.exists():
        import numpy as np
        ids = np.memmap(val_bin, dtype=np.uint16, mode="r")[:4096].tolist()
    else:
        ids = list(range(min(2048, vocab))) * 2
    check = verify_logits(model, out_dir, token_ids=ids,
                          context=preset.block_size)
    print(json.dumps(check, indent=2))
    if not check["match"]:
        die(f"exported logits differ by {check['max_abs_logit_diff']:.3e}, "
            f"above the {check['tolerance']} tolerance. "
            f"{check['what_a_failure_would_mean']}")
    write_receipt(run_dir, "export", {"export": info, "logit_check": check})
    print("\nexport OK")
    return 0


def cmd_document(args) -> int:
    run_dir = Path(args.run_dir)
    v = require(run_dir, "verify")
    p = read_receipt(run_dir, "plots") or {}
    e = read_receipt(run_dir, "evaluate") or {}
    x = read_receipt(run_dir, "export") or {}
    g = read_receipt(run_dir, "generate") or {}
    from research.posttrain.cards import model_card, experiment_report
    rec_path = run_dir / "record.signed.json"
    record = json.loads(rec_path.read_text()) if rec_path.is_file() else None
    card = model_card(verify=v, plots=p, evaluate=e, export=x, generate=g, record=record)
    report = experiment_report(run_dir=run_dir, verify=v, plots=p,
                               evaluate=e, export=x, generate=g)
    (receipts_dir(run_dir) / "MODEL_CARD.md").write_text(card)
    (receipts_dir(run_dir) / "EXPERIMENT_REPORT.md").write_text(report)
    print(f"  MODEL_CARD.md        {len(card):,} chars")
    print(f"  EXPERIMENT_REPORT.md {len(report):,} chars")
    write_receipt(run_dir, "document",
                  {"model_card": "MODEL_CARD.md", "report": "EXPERIMENT_REPORT.md"})
    print("document OK")
    return 0


def cmd_attest(args) -> int:
    run_dir = Path(args.run_dir)
    for stage in ("verify", "evaluate", "plots", "export", "document"):
        require(run_dir, stage)
    from vidimus.audit.canonical import canonicalize
    from vidimus.audit.keys import generate_keypair, load_keypair
    from vidimus.audit.signing import sign_hex
    import hashlib

    original = json.loads((run_dir / "record.signed.json").read_text())
    stages = {s: read_receipt(run_dir, s)
              for s in ("verify", "evaluate", "generate", "plots", "export",
                        "document")}

    pem = os.environ.get("VIDIMUS_SIGNING_KEY_PEM")
    if pem and Path(pem).exists():
        kp = load_keypair(Path(pem))
        key_source = f"persistent key from {pem}"
    else:
        kp = generate_keypair()
        key_source = ("EPHEMERAL key generated in this process: the "
                      "attestation has integrity but NO provenance. Set "
                      "VIDIMUS_SIGNING_KEY_PEM to a persistent key and "
                      "register its fingerprint to fix this.")

    body = {
        "schema": "vidimus.posttrain-evaluation.v1",
        "bound_to": {
            "pretraining_record_content_hash": original.get("content_hash"),
            "pretraining_record_key_id": original.get("key_id"),
            "checkpoint_sha256": stages["verify"]["checkpoint"].get("sha256"),
            "dataset_digest": original.get("dataset_digest"),
        },
        "stages": {k: _digest_stage(v) for k, v in stages.items() if v},
        "attests": [
            "the evaluation, export and documents listed here were produced "
            "from the checkpoint whose sha256 is recorded above",
            "the exported model's logits matched the original within the "
            "recorded tolerance, on the recorded token sequences",
        ],
        "does_not_attest": [
            "that the model is good, useful, or fit for any purpose",
            "that the perplexity is competitive with any published figure",
            "that the signing key belongs to anyone in particular, unless a "
            "persistent registered key was used",
            "that the corpus licence permits any particular downstream use",
        ],
        "key_source": key_source,
        "key_id": kp.fingerprint,
        "issued_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    content_hash = hashlib.sha256(canonicalize(body)).hexdigest()
    signed = {**body, "content_hash": content_hash,
              "signature": sign_hex(kp.private_key, content_hash.encode()),
              "public_key": kp.public_key_hex}
    out = receipts_dir(run_dir) / "posttrain.record.signed.json"
    out.write_text(json.dumps(signed, indent=2))
    print(f"  {out}")
    print(f"  bound to pretraining record {original.get('content_hash', '')[:16]}...")
    print(f"  key: {key_source}")
    write_receipt(run_dir, "attest", {"record": str(out),
                                      "content_hash": content_hash,
                                      "key_source": key_source})
    print("attest OK")
    return 0


def _digest_stage(receipt: dict) -> dict:
    import hashlib
    from vidimus.audit.canonical import canonicalize
    return {"written_utc": receipt.get("written_utc"),
            "digest": hashlib.sha256(canonicalize(receipt)).hexdigest()}


def cmd_all(args) -> int:
    for fn in (cmd_verify, cmd_evaluate, cmd_generate, cmd_plots, cmd_export,
               cmd_document, cmd_attest):
        print(f"\n{'='*70}\n{fn.__name__.replace('cmd_', '')}\n{'='*70}")
        rc = fn(args)
        if rc:
            return rc
    print("\nall post-training stages complete")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["verify", "evaluate", "generate", "plots",
                                      "export", "document", "attest", "all"])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", default=str(WORK / "data"))
    ap.add_argument("--trusted-keys", default=None)
    ap.add_argument("--checkpoint-sha256", default=None)
    ap.add_argument("--allow-unsigned", action="store_true",
                    help="verify a run that has no signed record, against --checkpoint-sha256 only; recorded as UNSIGNED")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--skip-contamination", action="store_true")
    args = ap.parse_args()
    return {"verify": cmd_verify, "evaluate": cmd_evaluate,
            "generate": cmd_generate, "plots": cmd_plots, "export": cmd_export,
            "document": cmd_document, "attest": cmd_attest,
            "all": cmd_all}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
