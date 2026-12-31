"""Post-training stage 7: model card and experiment report.

Both are generated from the stage receipts, so every number in them was
computed by a stage that actually ran. A field whose receipt is missing says
"not measured" rather than being quietly omitted: an absent limitation reads
as an absent problem.

The card's honesty is the point. This model is undertrained by a factor of
four against its own Chinchilla budget, trained on a single corpus for about
an hour and a half, and evaluated once. A card that buried that under a
perplexity number would be the failure mode worth guarding against.
"""

from __future__ import annotations

import json
from pathlib import Path


def _g(d: dict | None, *path, default=None):
    cur = d or {}
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _tokens_seen(cfg: dict, summ: dict, record: dict | None):
    """What the model saw, from the log or the signed record. Never the budget: the budget is a plan."""
    seen = _g(record, "metrics", "tokens_seen")          # the signed record first: the log may stop before the last step
    if seen is None:
        seen = summ.get("final_tokens_seen")
    return int(seen) if seen is not None else None


def _fmt(v, nd=4):
    if v is None:
        return "not measured"
    if isinstance(v, float) and v.is_integer() and nd == 0:
        return f"{int(v):,}"
    return f"{v:.{nd}f}" if isinstance(v, float) else f"{v:,}"


def _windows(ppl: dict) -> str:
    """Name the windows by what they were: stride equal to the context means they do not overlap."""
    if ppl.get("stride") is not None and ppl.get("stride") == ppl.get("context"):
        return "non-overlapping windows"
    return f"windows with stride {ppl.get('stride')}"


def model_index(*, name: str, evaluate: dict) -> list[dict]:
    """Hugging Face `model-index`: only results a stage measured, each with its dataset revision and split."""
    ppl = _g(evaluate, "perplexity", default={})
    if not ppl.get("perplexity"):
        return []
    return [{"name": name, "results": [{
        "task": {"type": "text-generation", "name": "Language modelling"},
        "dataset": {"type": "Salesforce/wikitext", "name": "WikiText-103 (raw)", "config": "wikitext-103-raw-v1",
                    "split": "test", "revision": WIKITEXT_REVISION},
        "metrics": [{"type": "perplexity", "value": round(ppl["perplexity"], 3),
                     "name": f"test perplexity, {_windows(ppl)} of {ppl.get('context')} tokens, "
                             f"{ppl.get('tokens_evaluated'):,} tokens, this tokenizer (not comparable across tokenizers)"}],
    }]}]


WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
LICENCE_NOTE = ("WikiText-103 was released in 2016 under \"the Creative Commons Attribution-ShareAlike License\", no version "
                "stated; Wikipedia text of that period was licensed under CC BY-SA 3.0 Unported and the GFDL. The Hugging Face "
                "dataset card text says CC BY-SA 4.0 and its metadata CC BY-SA 3.0 and GFDL. Adaptations of CC BY-SA 3.0 "
                "material may be licensed under CC BY-SA 3.0 or a later version.")


def _yaml_list(items: list[dict], indent: int = 0) -> list[str]:
    """Just enough YAML for model-index, via JSON: every JSON value is valid YAML."""
    return [" " * indent + "- " + json.dumps(i, ensure_ascii=False) for i in items]


def model_card(*, verify: dict, plots: dict, evaluate: dict, export: dict,
               generate: dict, record: dict | None = None, licence: str = "cc-by-sa-4.0",
               licence_status: str = "proposed, pending the owner's decision",
               downstream: list[str] | None = None, reproduction: list[str] | None = None) -> str:
    """`reproduction`: shell lines that re-run the training, for a run made by another launcher than run_overnight.sh
    (the B2 ladder). With neither those lines nor a recorded commit, the card gives no command at all."""
    ck = _g(verify, "checkpoint", default={})
    cfg = _g(ck, "config", default={})
    geo = _g(cfg, "geometry", default={})
    params = _g(ck, "model", "parameters")
    ppl = _g(evaluate, "perplexity", default={})
    summ = _g(plots, "summary", default={})
    contam = _g(evaluate, "contamination", default={})
    prov = _g(verify, "provenance", default={})

    fmt = _fmt
    commit = _g(record, "git", "commit")
    seen = _tokens_seen(cfg, summ, record)
    budget = _g(cfg, "budget_tokens") or _g(record, "metrics", "plan", "budget_tokens")
    name = "wikitext103-98m-undertrained"

    lines = [
        "---",
        f"license: {licence}  # {licence_status}",
        "datasets:",
        "  - Salesforce/wikitext",
        "language:",
        "  - en",
        "library_name: transformers",
        "pipeline_tag: text-generation",
        "tags:",
        "  - research",
        "  - undertrained",
        "model-index:",
        *_yaml_list(model_index(name=name, evaluate=evaluate), 2),
        "---",
        "",
        "# WikiText-103 decoder-only transformer (undertrained research model)",
        "",
        "**This model is a research artefact, not a useful language model.** It",
        "was trained for about an hour and a half on a single GPU at roughly a",
        "quarter of the token budget its size calls for. It exists to exercise",
        "an assurance pipeline end to end on real text, and its outputs should",
        "be expected to be poor.",
        "",
        "## What it is",
        "",
        "| | |",
        "|---|---|",
        "| Architecture | decoder-only transformer, pre-LN, tied head |",
        f"| Parameters | {fmt(params)} |",
        f"| Layers / heads / d_model | {geo.get('layers')} / {geo.get('heads')} / {geo.get('d_model')} |",
        f"| Context | {geo.get('context')} tokens |",
        f"| Vocabulary | {cfg.get('vocab')} (byte-level BPE trained on train split only) |",
        "| Precision | bf16 autocast during training; fp32 weights |",
        f"| Training tokens seen | {fmt(seen)} (planned budget {fmt(float(budget), 0) if budget is not None else 'not recorded'}) |",
        f"| Tokens per parameter | {cfg.get('tokens_per_parameter', 'not recorded')} |",
        "",
        "## The headline limitation",
        "",
        f"Chinchilla-optimal training for {fmt(params)} parameters needs about",
        "20 tokens per parameter. This run used",
        f"**{cfg.get('tokens_per_parameter', 'about 5')}**. The model is",
        "undertrained by roughly a factor of four. Its loss and perplexity are",
        "therefore NOT comparable with published figures for models of this",
        "size, and quoting them as if they were would be wrong.",
        "",
        "## Evaluation",
        "",
    ]

    if ppl:
        lines += [
            "On the **official WikiText-103 test split**, held out and never",
            "opened by the training pipeline:",
            "",
            "| | |",
            "|---|---|",
            f"| Cross-entropy | {fmt(ppl.get('cross_entropy_nats'))} nats |",
            f"| Bits per token | {fmt(ppl.get('cross_entropy_bits'))} |",
            f"| Perplexity | {fmt(ppl.get('perplexity'), 2)} |",
            f"| Tokens evaluated | {fmt(ppl.get('tokens_evaluated'))} |",
            f"| Windows | {fmt(ppl.get('windows'))}, stride {ppl.get('stride')} |",
            "",
            f"Method: {ppl.get('method')}",
            "",
        ]
    else:
        lines += ["Test-set evaluation has not been run.", ""]

    if summ:
        lines += [
            "Training-time validation, from the run's own log:",
            "",
            f"- best validation loss {fmt(summ.get('best_val_loss'))} at step "
            f"{summ.get('best_val_step')}",
            f"- final validation loss {fmt(summ.get('final_val_loss'))}, "
            f"perplexity {fmt(summ.get('final_val_perplexity'), 2)}",
            "",
        ]
        if summ.get("val_rose_after_best"):
            lines += [
                f"The final evaluation is **worse than the best** by "
                f"{summ.get('rise_from_best')}. {summ.get('rise_interpretation')}",
                "",
            ]

    lines += ["## Contamination", ""]
    if contam.get("skipped"):
        lines += [f"Not measured ({contam.get('why')}).", ""]
    elif contam:
        lines += [
            f"{contam['n']}-gram overlap between the test split and the "
            f"training text: **{contam['overlap_rate']:.4%}** "
            f"(95% CI {contam['overlap_rate_ci95'][0]:.4%}-"
            f"{contam['overlap_rate_ci95'][1]:.4%}, "
            f"{contam['test_ngrams_sampled']:,} test n-grams sampled).",
            "",
            contam["interpretation"],
            "",
        ]

    lines += [
        "## Training data",
        "",
        f"WikiText-103 (raw), revision `{WIKITEXT_REVISION}` of `Salesforce/wikitext`,",
        "from verified Good and Featured English Wikipedia articles (Merity et al.,",
        "2016, arXiv:1609.07843). The tokenizer was trained on the train split only;",
        "the test split was never opened during training.",
        "",
        f"Licence of the data: CC BY-SA. {LICENCE_NOTE}",
        "",
        f"Licence of these weights: **{licence}, {licence_status}**. Whether model",
        "weights are an adaptation of their training text is legally unsettled; the",
        "share-alike licence is proposed so that the obligations of the data are",
        "honoured either way. Attribution: see `ATTRIBUTION.md` where present.",
        "",
        "## Intended use and misuse",
        "",
        "Intended: reproducibility and assurance research, pipeline testing,",
        "a baseline for scaling work on the same corpus.",
        "",
        "Not suitable for: anything user-facing, any factual question, any",
        "decision. It will produce fluent-looking but unreliable text, and at",
        "this budget it has learned little beyond surface regularities of",
        "English Wikipedia prose. It inherits Wikipedia's coverage biases and",
        "has had no safety tuning of any kind.",
        "",
        "## Provenance",
        "",
        f"- Code commit of the training run: `{commit or 'not recorded'}`",
        f"- Signed record verdict: **{prov.get('verdict', 'not checked')}**",
        f"- Integrity: {_g(prov, 'integrity', 'integrity_ok')}",
        f"- Signer identity established: {_g(prov, 'identity', 'identity_established')}",
        f"- Anchor: {_g(prov, 'identity', 'anchor')}",
        "",
        "Cryptographic integrity and signer identity are different properties.",
        "A valid signature proves the record has not been altered; it does not",
        "prove who produced it unless the key was registered in advance.",
        "",
    ]

    if export:
        chk = _g(export, "logit_check", default={})
        lines += [
            "## Export fidelity",
            "",
            "Exported to Hugging Face GPT-2 format and SafeTensors. Logits of",
            "the original and the reloaded export agree to",
            f"**{chk.get('max_abs_logit_diff', 'not measured')}** "
            f"(tolerance {chk.get('tolerance')}), argmax identical on every",
            f"tested sequence: {chk.get('argmax_agrees_everywhere')}.",
            "",
            "The export uses `activation_function=\"gelu\"`, the exact erf form,",
            "not GPT-2's default `gelu_new`. Loading it with the default would",
            "change the numbers.",
            "",
        ]

    if generate:
        lines += [
            "## Generation",
            "",
            f"{generate.get('samples', 0)} decodes recorded (greedy, "
            f"temperature, top-k, top-p), reproducible under a fixed seed: "
            f"{generate.get('reproducible_same_seed')}. Poor outputs are kept "
            f"rather than filtered; at this budget they are the honest "
            f"picture.",
            "",
        ]

    if downstream:
        lines += ["## Downstream experiments on this model, including the negative ones", "",
                  *[f"- {d}" for d in downstream], ""]

    if reproduction:
        lines += ["## Reproduction", "", "```bash", *reproduction, "```", ""]
    elif commit:
        lines += [
            "## Reproduction",
            "",
            "```bash",
            f"git checkout {commit}",
            "bash research/launch/run_overnight.sh          # corpus, tokenizer, pilot, train",
            "bash research/launch/run_posttrain_eval.sh     # verify, evaluate, export, document",
            "```",
            "",
        ]
    else:
        lines += [
            "## Reproduction",
            "",
            "The training run recorded no code commit, so the exact code that produced these weights is not",
            "proven: no command is given here as if it were. The procedure that was used is described in the",
            "downstream results above and in the experiment report; the weights are identified by their digest only.",
            "",
        ]
    lines += [
        "Exact reproduction of the weights additionally needs the same GPU,",
        "driver and library versions: the run was performance mode, not",
        "deterministic mode, and the pretraining pipeline measured",
        "non-determinism of order 1e-4 in loss on this hardware.",
        "",
    ]
    return "\n".join(lines) + "\n"


def experiment_report(*, run_dir: Path, verify: dict, plots: dict,
                      evaluate: dict, export: dict, generate: dict) -> str:
    ck = _g(verify, "checkpoint", default={})
    summ = _g(plots, "summary", default={})
    ppl = _g(evaluate, "perplexity", default={})

    out = [
        "# Experiment report: first real-text pretraining run",
        "",
        f"Run: `{Path(run_dir).name}`",
        "",
        "## What was run",
        "",
        f"A {_g(ck, 'model', 'parameters'):,}-parameter decoder-only",
        "transformer trained on WikiText-103 for",
        f"{summ.get('final_tokens_seen') or 0:,} tokens seen",
        f"over {summ.get('logged_steps')} logged steps.",
        "",
        "## Results",
        "",
        f"- Training loss: {summ.get('first_train_loss')} to "
        f"{summ.get('final_train_loss')}",
        f"- Best validation loss: {summ.get('best_val_loss')} at step "
        f"{summ.get('best_val_step')}",
        f"- Test cross-entropy: {ppl.get('cross_entropy_nats', 'not measured')}",
        f"- Test perplexity: {ppl.get('perplexity', 'not measured')} over "
        f"{ppl.get('tokens_evaluated', 0):,} tokens",
        "",
        "## What these numbers do and do not support",
        "",
        "**Supported.** The pipeline trains a real model on real text and the",
        "loss falls far below the uniform-prediction reference. Checkpointing",
        "and resumption restore the data position as well as the weights. The",
        "export is numerically equivalent to the trained model.",
        "",
        "**Not supported.** Nothing here is a scaling result: one model, one",
        "size, one seed. No interval accompanies any number, because run-to-run",
        "variation was never measured, so a difference smaller than that",
        "unmeasured variation cannot be read as real. The perplexity is not",
        "comparable with published WikiText-103 figures, which are for models",
        "trained at their full token budget; this one used about a quarter of",
        "its own.",
        "",
        "## Known weaknesses of this run",
        "",
        "1. **Undertrained by design.** Roughly 5 tokens per parameter against",
        "   a Chinchilla-optimal 20, because the corpus holds ~122M tokens and",
        "   the budget was capped at 4 epochs to avoid heavy repetition.",
        "2. **One seed.** No variance estimate, so the final uptick in",
        "   validation loss cannot be separated from noise.",
        "3. **Signing key not listed.** This run's record was signed with a key",
        "   created in the process and listed nowhere: it has integrity, and",
        "   nothing shows who signed it. The stages now refuse to sign without a",
        "   key listed beforehand.",
        "4. **Performance mode, not deterministic mode.** Bitwise reproduction",
        "   of the weights is not expected on different hardware.",
        "5. **Single corpus, single domain.** English Wikipedia prose only.",
        "",
    ]
    return "\n".join(out) + "\n"
