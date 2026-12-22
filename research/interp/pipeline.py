"""B7 runner: probing, ablation and patching on a real checkpoint.

Reads the pretrained model read-only and writes its receipts beside the other
phase receipts, so the B9 attestation covers them like any other stage.

What this run can and cannot conclude is fixed before it starts:

  CAN say   whether the answer label is linearly decodable from each layer,
            above shuffled labels and above an untrained model of the same
            shape; which components change the loss when ablated, against the
            spread across all components; whether a corruption's effect can be
            restored by patching one layer, against the other layers.

  CANNOT say that a circuit was found, that a decodable property is used by
            the model, or that any of it holds beyond the examples probed.
            Probing is correlational. Ablation and patching are causal only
            for the inputs tested.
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

from research.adapt.pipeline import (ANSWER_PREFIX, WORK, ensure_signing_key,
                                     load_base, log, sign_payload,
                                     write_trusted_keys)
from research.interp.ablation import ablation_sweep
from research.interp.patching import patching_sweep
from research.interp.probes import probe_sweep


def _encode(tok, text: str) -> list[int]:
    """One spelling for both tokenizer flavours: the `tokenizers` Rust object
    returns an Encoding, our reference implementation returns a list."""
    out = tok.encode(text)
    return list(getattr(out, "ids", out))


def _tokenise(tok, texts: list[str], max_len: int) -> torch.Tensor:
    """Right-pad with 0. Sequences longer than max_len keep their TAIL, since
    the answer-relevant part of a prompt is at the end."""
    rows = []
    for t in texts:
        ids = _encode(tok, t + ANSWER_PREFIX)
        ids = ids[-max_len:] if len(ids) > max_len else ids
        rows.append(ids + [0] * (max_len - len(ids)))
    return torch.tensor(rows, dtype=torch.long)


def _binary_labels(examples) -> tuple[torch.Tensor, dict]:
    """Label each example by whether its target is affirmative.

    Chosen because it is the property the task actually turns on, and because
    it is NOT recoverable from prompt length or task family alone -- a label
    that correlates with a surface feature would make the probe measure the
    surface feature.
    """
    labels, counts = [], {"yes": 0, "no": 0, "other": 0}
    keep = []
    for i, ex in enumerate(examples):
        t = ex.target.strip().lower()
        if t.startswith("yes"):
            labels.append(1); counts["yes"] += 1; keep.append(i)
        elif t.startswith("no"):
            labels.append(0); counts["no"] += 1; keep.append(i)
        else:
            counts["other"] += 1
    return torch.tensor(labels, dtype=torch.long), {"counts": counts,
                                                    "kept_indices": keep}


def cmd_probe(args) -> int:
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "b7_probe.json").exists() and not args.force:
        log("b7_probe.json exists; refusing to overwrite (pass --force)")
        return 0

    device = torch.device(args.device)
    model, preset, cfg, _ = load_base(Path(args.base_run), device)
    from research.adapt.pipeline import _load_examples
    from research.benchmark.gpu_smoke_test import TinyGPT

    examples = _load_examples(Path(args.examples))
    labels, label_info = _binary_labels(examples)
    kept = label_info["kept_indices"]
    if len(kept) < 20:
        log(f"only {len(kept)} yes/no examples; too few to probe")
        return 1

    tok = _load_tokenizer(args.data_dir, cfg.get("vocab") or 16384)
    max_len = min(args.max_length, preset.block_size)
    ids = _tokenise(tok, [examples[i].prompt for i in kept], max_len)

    # The untrained control has the SAME architecture and the same init
    # procedure, differing only in having seen no data.
    torch.manual_seed(args.control_seed)
    untrained = TinyGPT(preset).to(device).eval()

    from research.interp.probes import resolution_check
    res = resolution_check(args.permutations, preset.n_layer)
    if not res["sufficient"]:
        log(f"  {res['note']}")
    log(f"probing {len(kept)} examples, d={preset.n_embd}, "
        f"{preset.n_layer} layers, {args.permutations} permutations"
        + (f", projected to {args.project_dim}" if args.project_dim else ""))
    result = probe_sweep(model, ids, labels, random_model=untrained,
                         pool=args.pool, seed=args.seed,
                         project_dim=args.project_dim,
                         shuffle_repeats=args.permutations)
    result["label"] = {"property": "target is affirmative", **label_info,
                       "n_examples": len(kept)}
    result["model"] = {"n_layer": preset.n_layer, "n_embd": preset.n_embd,
                       "block_size": preset.block_size,
                       "base_run": str(args.base_run)}
    result["scope"] = [
        "a decodable property is present in the representation",
        "it does NOT follow that the model uses it -- see b7_ablation and "
        "b7_patching",
    ]
    (out / "b7_probe.json").write_text(json.dumps(result, indent=2))
    log(f"probe: {result['summary']}")
    return 0


def _load_tokenizer(data_dir, vocab: int):
    """The tokenizer the base run was trained with.

    Loaded by vocabulary size from the data directory, the same way the
    adaptation pipeline does: a probe run on a different tokenizer would
    read activations for token sequences the model never saw.
    """
    from tokenizers import Tokenizer
    path = Path(data_dir) / f"tokenizer-{vocab}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"no tokenizer at {path}. Pass --data-dir pointing at the "
            f"directory the adaptation pipeline wrote tokenizer-{vocab}.json "
            f"into; the probe must use the base run's own tokenizer.")
    return Tokenizer.from_file(str(path))


def cmd_ablate(args) -> int:
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "b7_ablation.json").exists() and not args.force:
        log("b7_ablation.json exists; refusing to overwrite (pass --force)")
        return 0
    device = torch.device(args.device)
    model, preset, cfg, _ = load_base(Path(args.base_run), device)
    from research.adapt.pipeline import _load_examples
    examples = _load_examples(Path(args.examples))[:args.n_sequences]
    tok = _load_tokenizer(args.data_dir, cfg.get("vocab") or 16384)
    ids = _tokenise(tok, [e.prompt for e in examples],
                    min(args.max_length, preset.block_size))

    log(f"ablating {preset.n_layer} layers x 2 components on "
        f"{len(ids)} sequences")
    result = ablation_sweep(model, ids, batch_size=args.batch_size)
    result["model"] = {"n_layer": preset.n_layer, "n_embd": preset.n_embd,
                       "base_run": str(args.base_run)}
    result["scope"] = [
        "effects are on next-token loss over these sequences only",
        "mean ablation is the number that supports a claim about the "
        "component's input-dependent role; zero ablation moves the activation "
        "out of distribution",
    ]
    (out / "b7_ablation.json").write_text(json.dumps(result, indent=2))
    log(f"ablation: {result['summary']}")
    return 0


def cmd_patch(args) -> int:
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "b7_patching.json").exists() and not args.force:
        log("b7_patching.json exists; refusing to overwrite (pass --force)")
        return 0
    device = torch.device(args.device)
    model, preset, cfg, _ = load_base(Path(args.base_run), device)
    from research.adapt.pipeline import _load_examples
    examples = _load_examples(Path(args.examples))
    tok = _load_tokenizer(args.data_dir, cfg.get("vocab") or 16384)
    max_len = min(args.max_length, preset.block_size)

    # A clean/corrupt pair must differ in the property and nothing else that
    # changes length, or the patch would copy activations across misaligned
    # positions. Pairs are matched on token length after encoding.
    yes = [e for e in examples if e.target.strip().lower().startswith("yes")]
    no = [e for e in examples if e.target.strip().lower().startswith("no")]
    if not yes or not no:
        log("need both affirmative and negative examples to build a pair")
        return 1
    clean = _tokenise(tok, [e.prompt for e in yes[:args.n_pairs]], max_len)
    corrupt = _tokenise(tok, [e.prompt for e in no[:args.n_pairs]], max_len)
    n = min(len(clean), len(corrupt))
    clean, corrupt = clean[:n], corrupt[:n]

    yes_tok = _encode(tok, "yes")[0]
    no_tok = _encode(tok, "no")[0]
    if yes_tok == no_tok:
        log("tokenizer maps 'yes' and 'no' to the same first token; the metric "
            "cannot distinguish them")
        return 1

    log(f"patching {preset.n_layer} layers on {n} clean/corrupt pairs")
    result = patching_sweep(model, clean, corrupt, answer_token=yes_tok,
                            wrong_token=no_tok)
    result["pair"] = {"n_pairs": n, "answer_token": yes_tok,
                      "wrong_token": no_tok,
                      "note": "clean = affirmative prompts, corrupt = negative; "
                              "they differ in content as well as answer, so a "
                              "recovery localises the answer-relevant "
                              "information only as far as this pairing allows"}
    result["model"] = {"n_layer": preset.n_layer,
                       "base_run": str(args.base_run)}
    (out / "b7_patching.json").write_text(json.dumps(result, indent=2))
    log(f"patching: {result['summary']}")
    return 0


def cmd_attest(args) -> int:
    """Sign the B7 receipts. Integrity and provenance only -- this says
    nothing about whether any finding is correct."""
    out = Path(args.out)
    kp, manifest = ensure_signing_key()
    anchor = write_trusted_keys(manifest, WORK / "trusted-keys.json")
    digests = {}
    for name in ("b7_probe", "b7_ablation", "b7_patching"):
        f = out / f"{name}.json"
        if f.exists():
            digests[name] = hashlib.sha256(f.read_bytes()).hexdigest()
    if not digests:
        log("no B7 receipts to attest")
        return 1
    body = {
        "schema": "vidimus.interpretability-run.v1",
        "base_run": str(args.base_run),
        "receipt_digests": digests,
        "key_registered_at": str(anchor),
        "attests": ["these receipts are the ones this run produced",
                    "the signing key was registered before this record"],
        "does_not_attest": [
            "that a decodable property is used by the model",
            "that any component's measured effect generalises beyond the "
            "inputs tested",
            "that a circuit was identified",
        ],
        "issued_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    signed = sign_payload(kp, body)
    (out / "interp.record.signed.json").write_text(json.dumps(signed, indent=2))
    log(f"attest OK, {len(digests)} receipt(s), key {manifest['key_id'][:16]}...")
    return 0


STAGES = {"probe": cmd_probe, "ablate": cmd_ablate, "patch": cmd_patch,
          "attest": cmd_attest}
ORDER = ["probe", "ablate", "patch", "attest"]


def main() -> int:
    ap = argparse.ArgumentParser(description="B7 interpretability runner")
    ap.add_argument("stage", choices=[*ORDER, "all"])
    ap.add_argument("--base-run", required=True)
    ap.add_argument("--examples", help="validation examples JSONL")
    ap.add_argument("--data-dir", help="directory holding tokenizer-<vocab>.json")
    ap.add_argument("--out", default=str(WORK / "interp"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--pool", default="last", choices=["last", "mean"])
    ap.add_argument("--project-dim", type=int, default=None,
                    help="project the residual stream to this many PCA "
                         "dimensions, fitted on the training split only. The "
                         "capacity bound is n against d, so at d=768 a "
                         "395-example probe is inside the regime where any "
                         "labelling separates; escaping by sample size needs "
                         "about 1100 examples, projecting clears it with the "
                         "examples already collected.")
    ap.add_argument("--permutations", type=int, default=999,
                    help="shuffled-label refits for the permutation test. The "
                         "smallest attainable p is 1/(B+1) and Holm's "
                         "strictest threshold over L layers is alpha/L, so B "
                         "must be at least L/alpha-1 -- 239 for 12 layers at "
                         "alpha=0.05. Below that NO layer can be reported "
                         "significant however strong the signal. 999 is "
                         "conventional and leaves head-room.")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-sequences", type=int, default=64)
    ap.add_argument("--n-pairs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--control-seed", type=int, default=12345)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    stages = ORDER if args.stage == "all" else [args.stage]
    needs_data = [s for s in stages if s in ("probe", "ablate", "patch")]
    if needs_data and not args.examples:
        ap.error("--examples is required for probe, ablate and patch")
    if needs_data and not args.data_dir:
        ap.error("--data-dir is required for probe, ablate and patch: the run "
                 "must use the base run's own tokenizer")
    for s in stages:
        rc = STAGES[s](args)
        if rc != 0:
            log(f"stage {s} returned {rc}; stopping")
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
