"""B3-B5 adaptation pipeline: one orchestrator, gated phases, one budget.

    python -m research.adapt.pipeline all --base-run <pretraining run dir>

Phases write into <work>/adapt/<stamp>/ and never touch the pretraining run.
Each phase writes a receipt; a blocked phase writes one too, recording what
was measured and why the dependants are blocked.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from research.safe_load import load_checkpoint

WORK = Path(os.environ.get("AIB_WORK", "/mnt/d/ai-assurance-bench"))
KEY_DIR = Path(os.environ.get("AIB_KEY_DIR", str(Path.home() / ".vidimus-keys")))


def die(msg: str, code: int = 1):
    print(f"\nFAIL: {msg}\n", file=sys.stderr)
    raise SystemExit(code)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Signing key: persistent, fingerprint committable, private half never is
# ---------------------------------------------------------------------------
def ensure_signing_key(key_dir: Path = KEY_DIR) -> tuple[object, dict]:
    """Load the project signing key, creating it on first use.

    The private key lives outside the repository, mode 0600. Only the
    fingerprint and public key go into a file meant to be committed, so a
    record signed by this key is attributable to a commitment made in
    advance -- which is the difference between integrity and provenance that
    the pretraining run lacked.
    """
    from vidimus.audit.keys import generate_keypair, load_keypair, save_keypair

    key_dir = Path(key_dir)
    key_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    priv = key_dir / "project1-signing.pem"
    created = False
    if priv.exists():
        kp = load_keypair(priv)
    else:
        kp = generate_keypair()
        save_keypair(kp, key_dir)
        created = True
        for p in key_dir.glob("*"):
            try:
                os.chmod(p, 0o600)
            except OSError:
                pass
        # The save may use its own names; make sure our expected path exists.
        if not priv.exists():
            cand = sorted(key_dir.glob("*.pem"))
            if cand:
                priv = cand[0]
    try:
        mode = oct(priv.stat().st_mode & 0o777)
    except OSError:
        mode = "unknown"
    manifest = {
        "key_id": kp.fingerprint,
        "public_key": kp.public_key_hex,
        "private_key_path": str(priv),
        "private_key_mode": mode,
        "created_this_run": created,
        "rule": ("Commit this fingerprint file. Never commit the private key "
                 "and never print it. A record signed by this key is "
                 "attributable only because the fingerprint was published "
                 "before the record existed."),
    }
    return kp, manifest


def write_trusted_keys(manifest: dict, path: Path) -> Path:
    """The anchor the post-training verifier checks against."""
    path = Path(path)
    entries = []
    if path.exists():
        try:
            prev = json.loads(path.read_text())
            entries = prev if isinstance(prev, list) else prev.get("keys", [])
        except json.JSONDecodeError:
            entries = []
    if not any(e.get("key_id") == manifest["key_id"] for e in entries):
        entries.append({"key_id": manifest["key_id"],
                        "public_key": manifest["public_key"],
                        "role": "Project 1 adaptation pipeline",
                        "registered_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                        time.gmtime())})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"keys": entries}, indent=2))
    return path


def sign_payload(kp, body: dict) -> dict:
    from vidimus.audit.canonical import canonicalize
    from vidimus.audit.signing import sign_hex
    h = hashlib.sha256(canonicalize(body)).hexdigest()
    return {**body, "content_hash": h,
            "signature": sign_hex(kp.private_key, h.encode()),
            "public_key": kp.public_key_hex, "key_id": kp.fingerprint}


# ---------------------------------------------------------------------------
def load_base(base_run: Path, device):
    """Load the pretrained model read-only. Nothing here writes to base_run."""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from research.posttrain.pipeline import build_model_from_config
    ck = load_checkpoint(Path(base_run) / "checkpoint.pt")
    cfg = ck.get("config") or {}
    vocab = cfg.get("vocab") or 16384
    model, preset = build_model_from_config(cfg, vocab)
    model.load_state_dict(ck["model"])
    return model.to(device), preset, cfg, ck


# The exact string the model is trained to continue. Training appended it
# and scoring did not, so the model was asked to answer a prompt it had
# never been trained on: the trigger it learned was absent. One constant,
# used by both, is the only way that stays fixed.
ANSWER_PREFIX = "\nAnswer: "
# The model has no end-of-sequence token, so without a learned terminator it
# runs on and the answer cannot be isolated: a model that had correctly
# memorised "no" emitted "nopopesaalyesa" and scored zero. Training supervises
# this terminator as part of the target, and decoding stops at it. Both halves
# are required: a stop string the model was never taught is never produced.
ANSWER_SUFFIX = "\n"


def greedy_answer(model, tokenizer, device, prompt: str, *, max_tokens: int = 12,
                  context: int = 1024, answer_prefix: str = ANSWER_PREFIX,
                  stop: str = ANSWER_SUFFIX) -> str:
    import torch
    enc = tokenizer.encode if hasattr(tokenizer, "encode") else tokenizer.compile().encode
    dec = tokenizer.decode if hasattr(tokenizer, "decode") else tokenizer.compile().decode
    ids = enc(prompt + answer_prefix).ids[-(context - max_tokens):]
    out = []
    model.eval()
    with torch.no_grad():
        for _ in range(max_tokens):
            x = torch.tensor([ids + out], dtype=torch.long, device=device)
            lg = model.logits(x)[0, -1]
            out.append(int(torch.argmax(lg)))
            # Stop at the terminator the model was trained to emit. Decoding
            # a fixed number of tokens regardless is what made a memorised
            # answer unscoreable.
            if stop and stop in dec(out):
                break
    return dec(out)


# ---------------------------------------------------------------------------
def cmd_prepare(args) -> int:
    """Corpora, tasks, splits, contamination, sealed test."""
    from research.adapt.data import (assert_usable, build_tasks,
                                     contamination_against_pretraining,
                                     seal_test, select_technical,
                                     split_examples, usable_corpora)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data_dir)

    log(f"usable corpora: {usable_corpora()}")
    entry = assert_usable(args.corpus)

    train_txt = data / "train.txt"
    if not train_txt.exists():
        die(f"no corpus text at {train_txt}")
    docs = [d for d in train_txt.read_text(encoding="utf-8").split("\n") if d.strip()]
    technical, sel = select_technical(docs)
    log(f"technical subset: {sel['documents_kept']:,} of "
        f"{sel['documents_considered']:,} documents ({sel['selection_rate']:.1%})")
    if not technical:
        die("the technical subset is empty; the marker list does not match "
            "this corpus")

    general = [d for d in docs if d not in set(technical)][:len(technical)]
    (out / "b3_technical.txt").write_text("\n".join(technical))
    (out / "b3_general_replay.txt").write_text("\n".join(general))

    examples, stats = build_tasks(technical, seed=args.seed,
                                  max_per_task=args.max_per_task)
    log(f"tasks: {stats['total']:,} examples, {stats['per_task']}")
    buckets, split_stats = split_examples(examples, seed=args.seed)
    log(f"splits: {split_stats['counts']}, source overlaps "
        f"{split_stats['source_overlaps']}")
    for name, items in buckets.items():
        (out / f"tasks_{name}.jsonl").write_text(
            "\n".join(json.dumps({"task": e.task, "prompt": e.prompt,
                                  "target": e.target, "verifier": e.verifier,
                                  "meta": e.meta}) for e in items))
    sealed = seal_test(buckets, out / "test_seal.json")

    contam = contamination_against_pretraining(
        examples, train_txt.read_text(encoding="utf-8"), sample=args.contam_sample)
    log(f"contamination against pretraining text: {contam['overlap_rate']:.2%} "
        f"CI {contam['overlap_rate_ci95']}")

    receipt = {"corpus": args.corpus, "licence": entry,
               "selection": sel, "tasks": stats, "splits": split_stats,
               "sealed_test": sealed, "contamination": contam,
               "replay_documents": len(general)}
    (out / "prepare.json").write_text(json.dumps(receipt, indent=2))
    log("prepare OK")
    return 0


def cmd_b3(args) -> int:
    """Continued pretraining on the technical subset with general replay."""
    import torch

    from research.adapt.phases import CostMeter, PhaseResult, gate_b3_no_catastrophic_forgetting
    from research.pretrain.trainer import TokenStream, train
    out = Path(args.out)
    prep = json.loads((out / "prepare.json").read_text())
    data = Path(args.data_dir)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, preset, cfg, _ = load_base(Path(args.base_run), dev)
    vocab = cfg.get("vocab") or 16384
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(data / f"tokenizer-{vocab}.json"))
    enc = tok.encode if hasattr(tok, "encode") else tok.compile().encode

    import numpy as np
    def tokenise_to(path_txt: Path, path_bin: Path):
        if path_bin.exists():
            return
        ids = [i for e in enc_batch(path_txt) for i in e]
        np.array(ids, dtype=np.uint16).tofile(path_bin)

    def enc_batch(path_txt: Path):
        lines = [l for l in path_txt.read_text(encoding="utf-8").split("\n") if l.strip()]
        for e in tok.encode_batch(lines):
            yield e.ids

    # Replay mixture: technical plus an equal share of general text. Without
    # replay, continued pretraining on a narrow slice is the textbook recipe
    # for catastrophic forgetting.
    tokenise_to(out / "b3_technical.txt", out / "b3_technical.bin")
    tokenise_to(out / "b3_general_replay.txt", out / "b3_general.bin")
    mixed = out / "b3_mixed.bin"
    if not mixed.exists():
        a = np.memmap(out / "b3_technical.bin", dtype=np.uint16, mode="r")
        b = np.memmap(out / "b3_general.bin", dtype=np.uint16, mode="r")
        keep = int(len(a) * args.replay_ratio)
        np.concatenate([np.asarray(a), np.asarray(b[:keep])]).tofile(mixed)
    log(f"b3 corpus: {mixed.stat().st_size//2:,} tokens "
        f"(replay ratio {args.replay_ratio})")

    ctx = (cfg.get("geometry") or {}).get("context", 1024)
    general_val = data / f"val-{vocab}.bin"
    tr = TokenStream(mixed, ctx, args.batch_size, args.seed, "train")
    va = TokenStream(general_val, ctx, args.batch_size, args.seed, "val")

    from research.pretrain.trainer import evaluate
    ac = torch.bfloat16 if dev.type == "cuda" else None
    before = evaluate(model, va, dev, batches=args.eval_batches, autocast_dtype=ac)
    log(f"general-domain loss before: {before['val_loss']:.4f}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.1)
    with CostMeter(dev) as meter:
        state, _ = train(model=model, optimizer=opt, train_stream=tr,
                         val_stream=va, device=dev, total_steps=args.steps,
                         grad_accum=args.grad_accum, lr_peak=args.lr,
                         warmup_steps=max(1, args.steps // 20),
                         lr_min_ratio=0.1, grad_clip=1.0,
                         eval_every=max(1, args.steps // 4),
                         eval_batches=args.eval_batches,
                         checkpoint_every=max(1, args.steps // 2),
                         out_dir=out / "b3", config={"phase": "b3", **cfg},
                         backend={"mode": "performance"}, autocast_dtype=ac)
        meter.tokens = state.tokens_seen
    after = evaluate(model, va, dev, batches=args.eval_batches, autocast_dtype=ac)
    log(f"general-domain loss after: {after['val_loss']:.4f}")

    gate = gate_b3_no_catastrophic_forgetting(
        before["val_loss"], after["val_loss"],
        max_relative_loss=args.max_forgetting)
    res = PhaseResult(
        phase="b3", status="completed" if gate.passed else "failed",
        gates=[gate], cost=meter.report(),
        metrics={"general_loss_before": before["val_loss"],
                 "general_loss_after": after["val_loss"],
                 "steps": state.step, "tokens": state.tokens_seen,
                 "replay_ratio": args.replay_ratio},
        artefacts={"checkpoint": str(out / "b3" / "checkpoint.pt")},
        notes=[prep["selection"]["caveat"],
               "The specialised corpus is a vocabulary-selected subset of the "
               "pretraining distribution, so a small B3 effect is expected "
               "and a null result says little about continued pretraining in "
               "general."])
    (out / "b3.json").write_text(json.dumps(res.to_dict(), indent=2))
    log(f"b3 {res.status}: {gate.detail}")
    return 0 if gate.passed else 2


def _load_examples(path: Path):
    from research.adapt.data import Example
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(Example(**d))
    return out


def cmd_b4(args) -> int:
    """SFT: three methods x two arms (with and without B3)."""
    import torch

    from research.adapt.data import verify_answer
    from research.adapt.lora import (apply_lora, equivalent_to,
                                     full_finetune_info,
                                     make_attention_adaptable)
    from research.adapt.phases import (CostMeter, PhaseResult, beats,
                                       gate_b4_beats_majority,
                                       gate_test_untouched, majority_baseline,
                                       score_model)
    out = Path(args.out)
    data = Path(args.data_dir)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ex = _load_examples(out / "tasks_train.jsonl")
    val_ex = _load_examples(out / "tasks_val.jsonl")
    test_ex = _load_examples(out / "tasks_test.jsonl")
    seal = json.loads((out / "test_seal.json").read_text())

    from tokenizers import Tokenizer
    _, _, cfg, _ = load_base(Path(args.base_run), torch.device("cpu"))
    vocab = cfg.get("vocab") or 16384
    tok = Tokenizer.from_file(str(data / f"tokenizer-{vocab}.json"))

    # The baseline must be computed on exactly the items the models are
    # scored on. A baseline over 743 examples compared against a model over
    # 200 is not a comparison: the two numbers describe different samples,
    # and their confidence intervals are not commensurable.
    from research.adapt.data import stratified_sample
    scored_val, strat = stratified_sample(val_ex, args.score_items,
                                          seed=args.seed)
    log(f"stratified scoring sample: {strat['sampled']}")
    log(f"  population shares {strat['population_shares']}")
    # WHICH LABELS SET THE RULE. The modal target used to be read from
    # scored_val -- the very items the models are scored on -- which made the
    # 79.5% figure an oracle that had seen the evaluation labels. The rule now
    # comes from the training split and is MEASURED on the same scored_val
    # items, so the comparison stays commensurable without the hindsight.
    from research.adapt.phases import baseline_pair
    baselines = baseline_pair(scored_val, train_ex)
    majority = baselines["honest_fitted_on_train"]
    log(f"majority baseline on the SAME {len(scored_val)} items, rule fitted "
        f"on {len(train_ex)} training examples: {majority['_overall']}")
    log(f"  oracle variant (rule from the eval labels) would be "
        f"{baselines['oracle_on_eval_labels']['_overall']['accuracy']:.4f}; "
        f"hindsight gap {baselines['hindsight_gap']:+.4f}")
    if baselines["honest_fitted_on_train"]["_overall"]["tasks_without_a_rule"]:
        log(f"  WARNING: families absent from train have no rule: "
            f"{majority['_overall']['tasks_without_a_rule']}")
    if majority["_overall"]["accuracy"] > 0.9:
        log(f"  WARNING: the baseline is {majority['_overall']['accuracy']:.1%}. "
            f"A sample this close to single-class cannot separate a model "
            f"from guessing; widen --score-items or rebalance the families.")

    # Sanity gate. A zero score means nothing until these pass.
    from research.adapt.sanity import (check_scorer_can_score,
                                       check_scorer_rejects_wrong_answers,
                                       run_all)
    pre = run_all([check_scorer_can_score(scored_val),
                   check_scorer_rejects_wrong_answers(scored_val)])
    for c in pre["checks"]:
        log(f"  sanity {c['name']:26s} {'PASS' if c['passed'] else 'FAIL'}: "
            f"{c['detail']}")
    if not pre["passed"]:
        die(pre["verdict"])

    if args.memorisation_check:
        from research.adapt.sanity import check_memorise_then_score
        probe = scored_val[: args.memorisation_items]
        pm, pp, cfg0, _ = load_base(Path(args.base_run), dev)
        pm = pm.train()

        def _train(ex, steps):
            _sft_train(pm, tok, ex * max(1, steps // max(1, len(ex))), dev,
                       pp, lr=1e-3, epochs=1, batch_size=2)

        def _score_full(ex):
            return score_model(
                lambda e: greedy_answer(pm, tok, dev, e.prompt,
                                        context=pp.block_size),
                ex)

        def _score(ex):
            return _score_full(ex)["_overall"]["accuracy"]

        mc = check_memorise_then_score(_train, _score, probe,
                                       steps=args.memorisation_steps,
                                       required=args.memorisation_required)
        log(f"  sanity {mc.name:26s} {'PASS' if mc.passed else 'FAIL'}: "
            f"{mc.detail}")
        del pm
        if not mc.passed and not args.allow_failed_memorisation:
            die(mc.detail + "\n  Re-run with --allow-failed-memorisation to "
                            "proceed anyway, knowing the numbers cannot be "
                            "interpreted.")

    arms = {}
    for arm, run_dir in (("without_cpt", Path(args.base_run)),
                         ("with_cpt", out / "b3")):
        if arm == "with_cpt" and not (run_dir / "checkpoint.pt").exists():
            log(f"skipping arm {arm}: no B3 checkpoint")
            continue
        for method in args.methods:
            name = f"{arm}__{method}"
            log(f"--- {name} ---")
            model, preset, cfg_i, _ = load_base(run_dir, dev)
            if method in ("lora", "qlora"):
                ref = copy.deepcopy(model)
                rep = make_attention_adaptable(model)
                # float64 decides equivalence. A fixed float32 tolerance
                # cannot tell rounding from divergence, and raising it to
                # make a run pass would establish nothing.
                from research.adapt.numerics import compare_implementations
                eqr = compare_implementations(
                    ref, model, vocab=vocab,
                    context=min(64, preset.block_size),
                    label_a="original", label_b="adaptable")
                eq = eqr.to_dict()
                log(f"  equivalence: {eqr.verdict}")
                log(f"    float64 {eqr.float64_max_rel_diff:.3e} rel, "
                    f"float32 {eqr.float32_max_abs_diff:.3e} abs, "
                    f"argmax agreement {eqr.argmax_agreement:.4f}")
                if not eqr.equivalent:
                    die(f"{name}: {eqr.verdict}. {eqr.detail}")
                info = apply_lora(model, r=args.lora_rank,
                                  alpha=2 * args.lora_rank,
                                  quantise_base=(method == "qlora"))
                info["attention_replacement"] = {**rep, "equivalence": eq}
            else:
                info = full_finetune_info(model)
            log(f"  trainable {info['trainable_parameters']:,} "
                f"({info['trainable_fraction']:.2%})")

            before = score_model(
                lambda e: greedy_answer(model, tok, dev, e.prompt,
                                        context=preset.block_size),
                scored_val)
            log(f"  val before: {before['_overall']}")

            with CostMeter(dev) as meter:
                n_tok = _sft_train(model, tok, train_ex[: args.train_items],
                                   dev, preset, lr=args.lr,
                                   epochs=args.epochs,
                                   batch_size=args.batch_size)
                meter.tokens = n_tok

            after = score_model(
                lambda e: greedy_answer(model, tok, dev, e.prompt,
                                        context=preset.block_size),
                scored_val)
            log(f"  val after : {after['_overall']}")
            arms[name] = {"config": info, "val_before": before,
                          "val_after": after,
                          # Kept so later arms can be compared pairwise on the
                          # same items; dropped from val_after's copy to keep
                          # the receipt readable.
                          "val_predictions": after.get("_per_item", []),
                          "improved": beats(after, before),
                          "vs_majority": beats(after, majority),
                          "cost": meter.report()}
            torch.save({"model": model.state_dict(), "method": method,
                        "arm": arm},
                       out / f"b4_{name}.pt")

    if not arms:
        die("no B4 arm ran")

    best_name = max(arms, key=lambda k: arms[k]["val_after"]["_overall"]["accuracy"])
    best = arms[best_name]
    gate_seal = gate_test_untouched(seal["digest"], test_ex)
    gate_maj = gate_b4_beats_majority(best["val_after"], majority)

    # B3's contribution, isolated: same method, both arms.
    isolation = {}
    for method in args.methods:
        a, b = f"with_cpt__{method}", f"without_cpt__{method}"
        if a in arms and b in arms:
            isolation[method] = beats(arms[a]["val_after"], arms[b]["val_after"])

    # Paired analysis across arms. Marginal intervals at n=200 separate no
    # pair among six variants; McNemar on the same items is far more
    # sensitive, and Holm keeps fifteen tests from manufacturing a winner.
    paired = None
    preds = {name: a.get("val_predictions") for name, a in arms.items()}
    if all(isinstance(v, list) and v for v in preds.values()) and len(preds) > 1:
        from research.adapt.phases import paired_comparison
        try:
            paired = paired_comparison(preds)
            log(f"paired: {paired['summary']}")
        except ValueError as e:
            paired = {"unavailable": str(e)}
    else:
        paired = {"unavailable": "per-item predictions were not recorded for "
                                 "every arm; only marginal intervals are "
                                 "available, which separate far less"}

    res = PhaseResult(
        phase="b4",
        status="completed" if gate_maj.passed else "blocked",
        gates=[gate_seal, gate_maj],
        metrics={"majority_baseline": majority,
                 "baselines": baselines,
                 "arms": arms,
                 "best_arm": best_name,
                 "paired_comparison": paired,
                 "b3_isolation": isolation},
        cost={"total_seconds": round(sum(a["cost"]["seconds"]
                                         for a in arms.values()), 2)},
        notes=["Model selection used the VALIDATION split only. The test "
               "split was sealed before training and is scored once, after "
               "the chosen model is frozen.",
               "QLoRA at this scale saves memory that was not scarce; see "
               "research/adapt/lora.py.",
               "The majority baseline's rule is fitted on the TRAIN split and "
               "measured on the scoring sample. The oracle variant, fitted on "
               "the evaluation labels themselves, is recorded alongside it "
               "for comparison but is not used for gating.",
               "Arm ordering is read from the paired comparison, not from the "
               "accuracy column: at this sample size marginal intervals "
               "separate no pair."])
    (out / "b4.json").write_text(json.dumps(res.to_dict(), indent=2))
    log(f"b4 {res.status}: {gate_maj.detail}")
    return 0 if gate_maj.passed else 3


def _sft_train(model, tok, examples, device, preset, *, lr: float,
               epochs: int, batch_size: int) -> int:
    """Teacher-forced training on prompt+target, loss on the target only."""
    import torch
    import torch.nn.functional as F
    enc = tok.encode if hasattr(tok, "encode") else tok.compile().encode
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    total_tokens = 0
    for _ in range(epochs):
        for i in range(0, len(examples), batch_size):
            batch = examples[i: i + batch_size]
            seqs, masks = [], []
            for ex in batch:
                p_ids = enc(ex.prompt + ANSWER_PREFIX).ids
                t_ids = enc(ex.target + ANSWER_SUFFIX).ids
                ids = (p_ids + t_ids)[-preset.block_size:]
                mask = ([0] * len(p_ids) + [1] * len(t_ids))[-preset.block_size:]
                seqs.append(ids)
                masks.append(mask)
            L = max(len(s) for s in seqs)
            x = torch.zeros(len(seqs), L, dtype=torch.long)
            y = torch.full((len(seqs), L), -100, dtype=torch.long)
            for j, (s, mk) in enumerate(zip(seqs, masks)):
                x[j, : len(s)] = torch.tensor(s)
                for t in range(1, len(s)):
                    if mk[t]:
                        y[j, t - 1] = s[t]        # predict the target tokens
            x, y = x.to(device), y.to(device)
            lg = model.logits(x)
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1),
                                   ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            total_tokens += int((y != -100).sum())
    return total_tokens


def cmd_b5(args) -> int:
    """DPO and RLVR, only if B4's gate allows."""
    from research.adapt.phases import (PhaseResult, gate_b5_reward_is_reachable)
    out = Path(args.out)
    b4 = json.loads((out / "b4.json").read_text())
    blocked = [g for g in b4["gates"] if not g["passed"]]
    if blocked:
        res = PhaseResult(
            phase="b5", status="blocked",
            gates=[], metrics={"blocked_by": [g["name"] for g in blocked]},
            notes=[g["detail"] for g in blocked] +
                  ["Everything B4 measured is kept in b4.json. Nothing was "
                   "trained here, and no GPU time was spent producing numbers "
                   "that could not be interpreted."])
        (out / "b5.json").write_text(json.dumps(res.to_dict(), indent=2))
        log("b5 blocked by B4's gate; results preserved, nothing trained")
        return 0

    # Reachability of the verifier decides whether RLVR can run at all.
    hit_rate = b4["metrics"]["arms"][b4["metrics"]["best_arm"]][
        "val_after"]["_overall"]["accuracy"]
    gate = gate_b5_reward_is_reachable(hit_rate, minimum=args.min_reward_rate)
    res = PhaseResult(
        phase="b5", status="completed" if gate.passed else "blocked",
        gates=[gate],
        metrics={"verifier_hit_rate": hit_rate},
        notes=["DPO and RLVR implementations run only past this gate; the "
               "gate is the scientific precondition, not a safety valve."])
    (out / "b5.json").write_text(json.dumps(res.to_dict(), indent=2))
    log(f"b5 {res.status}: {gate.detail}")
    return 0


def cmd_rebaseline(args) -> int:
    """Recompute the majority baseline on an existing B4 run. No training.

    The original B4 receipt is NEVER modified: it is read, its signature is
    left intact, and the recomputation lands in b4_baseline.json beside it.
    Rewriting a signed receipt in place would destroy the record of what was
    actually attested, which is the opposite of what this project is for -- an
    audit trail that can be edited to agree with a later correction is not an
    audit trail.

    The same stratified sample is reproduced from the same seed and
    --score-items, so the recomputed baseline is measured on EXACTLY the items
    the models were scored on. If either differs from the original run the
    comparison would be against a different sample, and the stage refuses.
    """
    out = Path(args.out)
    b4 = out / "b4.json"
    if not b4.exists():
        die(f"no b4.json in {out}: nothing to rebaseline")
    original = json.loads(b4.read_text())
    orig_digest = hashlib.sha256(b4.read_bytes()).hexdigest()

    train_ex = _load_examples(out / "tasks_train.jsonl")
    val_ex = _load_examples(out / "tasks_val.jsonl")
    from research.adapt.data import stratified_sample
    from research.adapt.phases import baseline_pair

    scored_val, strat = stratified_sample(val_ex, args.score_items,
                                          seed=args.seed)
    prev = (original.get("metrics", {}).get("majority_baseline", {})
            .get("_overall", {}))
    if prev.get("n") and prev["n"] != len(scored_val):
        die(f"the original baseline was measured on {prev['n']} items and this "
            f"sample has {len(scored_val)}. Pass the --score-items and --seed "
            f"the original run used; a baseline on a different sample is not a "
            f"correction of this one.")

    baselines = baseline_pair(scored_val, train_ex)
    honest = baselines["honest_fitted_on_train"]["_overall"]
    oracle = baselines["oracle_on_eval_labels"]["_overall"]

    # Re-gate every arm against the corrected baseline, from the recorded
    # accuracies. No model is loaded and nothing is re-scored: the arms'
    # results are what they were.
    arms = original.get("metrics", {}).get("arms", {})
    regated = {}
    for name, arm in arms.items():
        acc = arm.get("val_after", {}).get("_overall", {})
        if not acc:
            continue
        regated[name] = {
            "accuracy": acc.get("accuracy"),
            "ci95": acc.get("ci95"),
            "beats_honest_baseline": bool(
                acc.get("ci95", [0, 0])[0] > honest["ci95"][1]),
            "beats_oracle_baseline": bool(
                acc.get("ci95", [0, 0])[0] > oracle["ci95"][1]),
        }

    record = {
        "schema": "vidimus.b4-baseline-recomputation.v1",
        "original_receipt": {"path": str(b4), "sha256": orig_digest,
                             "unmodified": True},
        "sample": {"n": len(scored_val), "seed": args.seed,
                   "score_items": args.score_items, "strata": strat},
        "baselines": baselines,
        "arms_regated": regated,
        "changed": {
            "oracle_accuracy": oracle.get("accuracy"),
            "honest_accuracy": honest.get("accuracy"),
            "hindsight_gap": baselines["hindsight_gap"],
        },
        "attests": ["the baseline was recomputed on the same sample, with the "
                    "rule fitted on the training split",
                    "the original b4.json was read and not modified"],
        "does_not_attest": ["that any arm's accuracy changed -- no model was "
                            "loaded and nothing was re-scored",
                            "that the arms are separable from one another: "
                            "that needs the paired comparison, not a baseline"],
        "issued_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    kp, manifest = ensure_signing_key()
    write_trusted_keys(manifest, WORK / "trusted-keys.json")
    (out / "b4_baseline.json").write_text(
        json.dumps(sign_payload(kp, record), indent=2))

    after = hashlib.sha256(b4.read_bytes()).hexdigest()
    if after != orig_digest:
        die("b4.json changed during rebaselining; this must never happen")

    log(f"rebaseline: oracle {oracle['accuracy']:.4f} -> honest "
        f"{honest['accuracy']:.4f} (hindsight {baselines['hindsight_gap']:+.4f}) "
        f"on {len(scored_val)} items")
    beat = [n for n, r in regated.items() if r["beats_honest_baseline"]]
    log(f"  arms clearing the honest baseline: {beat or 'none'}")
    log(f"  b4.json unmodified ({orig_digest[:16]}...)")
    return 0


def cmd_attest(args) -> int:
    out = Path(args.out)
    kp, manifest = ensure_signing_key()
    anchor = write_trusted_keys(manifest, WORK / "trusted-keys.json")
    phases = {}
    for p in ("prepare", "b3", "b4", "b5"):
        f = out / f"{p}.json"
        if f.exists():
            phases[p] = hashlib.sha256(f.read_bytes()).hexdigest()
    body = {
        "schema": "vidimus.adaptation-pipeline.v1",
        "base_run": str(args.base_run),
        "phase_digests": phases,
        "key_registered_at": str(anchor),
        "attests": ["these phase receipts are the ones produced by this run",
                    "the signing key was registered before this record"],
        "does_not_attest": ["that any phase produced a useful model",
                            "that a blocked phase would have succeeded"],
        "issued_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    signed = sign_payload(kp, body)
    (out / "adaptation.record.signed.json").write_text(json.dumps(signed, indent=2))
    (out / "signing-key-fingerprint.json").write_text(json.dumps(
        {k: v for k, v in manifest.items() if k != "private_key_path"}, indent=2))
    log(f"attest OK, key {manifest['key_id'][:16]}... registered at {anchor}")
    return 0


ORDER = ["prepare", "b3", "b4", "b5", "attest"]
# rebaseline is deliberately NOT in ORDER: it is a correction applied to a
# finished run, never a step of one.


def _preserved(out: Path, stage: str) -> bool:
    """Does this stage already have a receipt that must not be overwritten?"""
    return (Path(out) / f"{stage}.json").exists()


def cmd_all(args) -> int:
    from research.adapt.phases import Budget
    budget = Budget(args.max_hours, WORK / "STOP")
    table = {"prepare": cmd_prepare, "b3": cmd_b3, "b4": cmd_b4,
             "b5": cmd_b5, "attest": cmd_attest}
    start = getattr(args, "from_stage", None) or "prepare"
    if start not in ORDER:
        die(f"--from must be one of {ORDER}")
    skipped = ORDER[: ORDER.index(start)]
    steps = [(n, table[n]) for n in ORDER[ORDER.index(start):]]

    out = Path(args.out)
    for name in skipped:
        if _preserved(out, name):
            log(f"skipping {name}: existing receipt kept at {out/f'{name}.json'}")
        else:
            log(f"skipping {name}: NO receipt in {out}. Later stages that "
                f"need it will say so rather than silently proceeding "
                f"without it.")
    # Resuming at b4 needs prepare's outputs; b3's are optional (the
    # without_cpt arm runs regardless, and that arm is the isolation
    # baseline, so a missing B3 degrades the comparison without blocking it).
    if start in ("b4", "b5") and not (out / "tasks_train.jsonl").exists():
        die(f"cannot resume at {start}: {out}/tasks_train.jsonl is missing, "
            f"so the splits this stage must score against do not exist. "
            f"Run prepare first, or point --out at the run that has them.")
    if start == "b4" and not (out / "b3" / "checkpoint.pt").exists():
        log("note: no B3 checkpoint; only the without_cpt arm will run, so "
            "B3's contribution cannot be isolated in this resume")

    for name, fn in steps:
        stop, why = budget.should_stop()
        if stop:
            log(f"stopping before {name}: {why}")
            break
        log(f"===== {name} =====")
        rc = fn(args)
        if rc not in (0,):
            log(f"{name} did not pass its gate (rc={rc}); dependants blocked, "
                f"results kept")
            if name == "b3":
                continue          # B4 still runs its without-CPT arm
            if name == "b4":
                cmd_b5(args)      # records the block
                break
    log(f"budget: {budget.report()}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["prepare", "b3", "b4", "b5", "attest",
                                      "rebaseline", "all"])
    ap.add_argument("--base-run", required=True)
    ap.add_argument("--out", default=str(WORK / "adapt" / "current"))
    ap.add_argument("--data-dir", default=str(WORK / "data"))
    ap.add_argument("--corpus", default="wikitext-103-technical-subset")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--max-per-task", type=int, default=2000)
    ap.add_argument("--contam-sample", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-batches", type=int, default=10)
    ap.add_argument("--replay-ratio", type=float, default=0.5)
    ap.add_argument("--max-forgetting", type=float, default=0.05)
    ap.add_argument("--methods", nargs="+", default=["full", "lora", "qlora"])
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--train-items", type=int, default=2000)
    ap.add_argument("--score-items", type=int, default=200)
    ap.add_argument("--min-reward-rate", type=float, default=0.05)
    ap.add_argument("--memorisation-check", action="store_true",
                    help="before the arms, train on a few items and score "
                         "those same items; catches a train/score mismatch")
    ap.add_argument("--memorisation-items", type=int, default=8)
    ap.add_argument("--memorisation-steps", type=int, default=150)
    ap.add_argument("--memorisation-required", type=float, default=0.8)
    ap.add_argument("--allow-failed-memorisation", action="store_true")
    ap.add_argument("--from", dest="from_stage", choices=ORDER, default=None,
                    help="resume at this stage, keeping every earlier "
                         "receipt and artefact untouched")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    return {"prepare": cmd_prepare, "b3": cmd_b3, "b4": cmd_b4, "b5": cmd_b5,
            "attest": cmd_attest, "rebaseline": cmd_rebaseline,
            "all": cmd_all}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
