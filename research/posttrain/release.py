"""B10: assemble a local release package for the pretrained model. Uploads nothing.

    python -m research.posttrain.release --run-dir <run> --work <work dir> --out <new folder> \
        --licence-text <CC BY-SA 4.0 legal code, plain text>

It copies the exported files (never the training checkpoint), writes the files a `transformers` user needs, the model card, the
attribution, the results with the negative ones, the provenance status and reproduction instructions, then `SHA256SUMS`. It
refuses an existing output folder, refuses to write a file that contains an absolute path of this machine, and marks the package
as not authorised for publication. Whether it may be published is not this tool's decision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

from research.posttrain.cards import LICENCE_NOTE, WIKITEXT_REVISION, model_card
from research.posttrain.pipeline import UNSIGNED_VERDICT

NOT_AUTHORISED = """NOT AUTHORISED FOR PUBLICATION

This folder was prepared locally. Nobody has authorised publishing it, on Hugging Face or anywhere else.
Before any publication the owner must decide, in writing:
  - the licence of the weights and tokenizer (CC BY-SA 4.0 is a proposal only);
  - which files may be published.
"""

DETOK = [(" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), (" 's", "'s"), ("( ", "("), (" )", ")"),
         (" , ", ", "), (" : ", ": "), (" ; ", "; "), (" ! ", "! "), (" ?", "?"), (" .", ".")]
HEADING = re.compile(r"^ ?= ([^=].*?) = ?\n?$")
# Absolute paths of a local machine: WSL drives, home folders, root's home, the temporary folder, Windows profiles
# (single or JSON-escaped backslashes).
PRIVATE = re.compile(r"(/mnt/[a-z]/|/home/[^/\s\"']+|/Users/[^/\s\"']+|/root/|/tmp/|\b[A-Za-z]:\\{1,2}Users\b)")


def article_titles(rows: list[str]) -> tuple[list[str], int]:
    """Article titles of WikiText, in order, without repeats, detokenised as far as the rules above go.

    A title is a row ` = Title = ` with an empty row on each side. Requiring both empty rows matters: tables in the text produce
    rows such as ` = Position ; GP = ` that look like titles but sit between lines of text. Returns the titles and the number of
    title rows before repeats were removed."""
    seen, out, count = set(), [], 0
    for i, line in enumerate(rows):
        m = HEADING.match(line)
        if not m or i == 0 or i == len(rows) - 1 or rows[i - 1].strip() or rows[i + 1].strip():
            continue
        count += 1
        title = m.group(1)
        for a, b in DETOK:
            title = title.replace(a, b)
        if title not in seen:
            seen.add(title)
            out.append(title)
    return out, count


def wiki_url(title: str) -> str:
    from urllib.parse import quote
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="_(),'-.:!")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def tokenizer_files(tokenizer_json: Path, context: int) -> dict[str, dict]:
    """The tokenizer has one special token, `<|endoftext|>`, and the training stream never contained it: the whole train text was
    encoded as one stream. So no beginning or end token is declared; it is declared as padding only, which is masked."""
    vocab = json.loads(tokenizer_json.read_text())
    special = [t["content"] for t in vocab.get("added_tokens", []) if t.get("special")]
    if special != ["<|endoftext|>"]:
        raise SystemExit(f"unexpected special tokens {special}; this tool knows only the run's tokenizer")
    note = ("<|endoftext|> never occurred in the training stream: the model has no learned end of sequence. "
            "It is declared as padding only. Generation stops at max_length.")
    return {
        "tokenizer_config.json": {"tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": context,
                                  "bos_token": None, "eos_token": None, "unk_token": None,
                                  "pad_token": "<|endoftext|>", "add_prefix_space": False,
                                  # Without this the tokenizer also returns token_type_ids, which GPT-2 adds to every
                                  # position through the token embedding: measured, logits move by up to 9.
                                  "model_input_names": ["input_ids", "attention_mask"],
                                  "clean_up_tokenization_spaces": False, "_note": note},
        "special_tokens_map.json": {"pad_token": "<|endoftext|>"},
        "generation_config.json": {"_from_model_config": False, "bos_token_id": None, "eos_token_id": None,
                                   "pad_token_id": 0, "max_length": context, "do_sample": False},
    }


def _freeze_before(work: Path, started_at: str) -> Path | None:
    """The newest `pip-freeze-<UTC stamp>.txt` taken at or before the start of the run, or None."""
    start = started_at.replace("-", "").replace(":", "")[:15]          # 2026-12-21T17:10:28+00:00 -> 20261221T171028
    stamped = [(f.stem.removeprefix("pip-freeze-")[:15], f) for f in work.glob("pip-freeze-*.txt")]
    before = sorted((st, f) for st, f in stamped if re.fullmatch(r"\d{8}T\d{6}", st) and st <= start)
    return before[-1][1] if before else None


def build(*, run_dir: Path, work: Path, out: Path, licence_text: Path, downstream: list[str],
          export_check: dict | None = None, statement: dict | None = None) -> dict:
    if out.exists():
        raise SystemExit(f"{out} exists; this tool never writes into an existing folder")
    post = run_dir / "posttrain"
    export = post / "hf_export"
    receipts = {n: json.loads((post / f"{n}.json").read_text()) for n in
                ("verify", "plots", "evaluate", "export", "generate")}
    unsigned = receipts["verify"].get("provenance", {}).get("verdict") == UNSIGNED_VERDICT
    record = _ladder_record(run_dir) if unsigned else json.loads((run_dir / "record.signed.json").read_text())
    context = json.loads((export / "config.json").read_text())["n_positions"]

    if export_check is not None:
        for name, digest in export_check["files"].items():
            if sha256(export / name) != digest:
                raise SystemExit(f"the export-check receipt is about another {name}: its hash differs from {export / name}")

    out.mkdir(parents=True)
    files: dict[str, str] = {}

    def write(name: str, content: str | dict) -> None:
        text = content if isinstance(content, str) else json.dumps(content, indent=2, ensure_ascii=False) + "\n"
        if PRIVATE.search(text):
            raise SystemExit(f"{name} would contain an absolute path of this machine: {PRIVATE.search(text).group(0)}")
        (out / name).write_text(text, encoding="utf-8")

    for name in ("model.safetensors", "config.json", "tokenizer.json"):
        shutil.copy2(export / name, out / name)
        if sha256(out / name) != sha256(export / name):
            raise SystemExit(f"copy of {name} differs from its source")
        if name.endswith(".json") and (m := PRIVATE.search((out / name).read_text(encoding="utf-8"))):
            raise SystemExit(f"{name} contains an absolute path of this machine: {m.group(0)}")
    for name, content in tokenizer_files(export / "tokenizer.json", context).items():
        write(name, content)

    card = model_card(verify=receipts["verify"], plots=receipts["plots"], evaluate=receipts["evaluate"],
                      export=receipts["export"], generate=receipts["generate"], record=record,
                      downstream=downstream, reproduction=record.get("reproduction"))
    write("README.md", card)
    write("NOT_AUTHORISED_FOR_PUBLICATION.txt", NOT_AUTHORISED)
    write("LICENSE.proposed-CC-BY-SA-4.0.txt",
          "PROPOSED LICENCE, NOT DECIDED. The owner has not chosen the licence of these weights.\n\n"
          + licence_text.read_text(encoding="utf-8"))

    import pyarrow.parquet as pq
    rows: list[str] = []
    for shard in sorted((work / "data" / "wikitext-103-raw-v1").glob("train-*.parquet")):
        rows += pq.read_table(shard).column("text").to_pylist()
    titles, title_rows = article_titles(rows)
    write("ATTRIBUTION.md", "\n".join([
        "# Attribution", "",
        "These weights and this tokenizer were trained on **WikiText-103** (raw), by Stephen Merity, Caiming Xiong, James",
        "Bradbury and Richard Socher, \"Pointer Sentinel Mixture Models\", 2016, arXiv:1609.07843, as distributed in",
        f"`Salesforce/wikitext` at revision `{WIKITEXT_REVISION}`.", "",
        "WikiText-103 is made of English Wikipedia articles, written by Wikipedia contributors. The authors of each",
        "article are listed in its history, reachable from the article page below.", "",
        LICENCE_NOTE, "",
        "**Changes.** The text was tokenised and used to train a neural network. The weights contain no copy of the text",
        "in readable form, but a model can reproduce fragments of its training text. No article was edited.", "",
        f"## The {len(titles):,} article titles of the training split", "",
        f"{title_rows:,} title rows, {len(titles):,} distinct titles (WikiText-103 announces 28,475 training articles). A",
        "title row is a top-level heading with an empty row on each side; a few articles whose heading is not framed",
        "that way may be missing. Titles are shown with WikiText's tokenisation undone as far as simple rules allow, so",
        "some links need correcting by hand, and articles may have been renamed since 2016.", "",
        *[f"- [{t}]({wiki_url(t)})" for t in titles], ""]))

    ppl = receipts["evaluate"]["perplexity"]
    contam = receipts["evaluate"]["contamination"]
    summ = receipts["plots"]["summary"]
    write("eval_results.json", {
        "scope": "one training run, one seed; no run-to-run interval exists",
        "test_perplexity": {k: ppl[k] for k in ("perplexity", "cross_entropy_nats", "tokens_evaluated", "windows",
                                                "context", "stride", "method")},
        "measured_on": receipts["evaluate"].get("device"),
        "export_check": _export_check_text(export_check),
        "validation": {k: summ[k] for k in ("best_val_loss", "best_val_step", "final_val_loss")},
        "published_weights_are": "the final checkpoint; the best one was not kept",
        "contamination": {k: contam[k] for k in ("n", "overlap_rate", "overlap_rate_ci95", "test_ngrams_sampled")},
        "downstream_experiments": downstream,
    })

    freeze = _freeze_before(work, record["started_at"])
    env = freeze.read_text() if freeze else "not recorded\n"
    write("REPRODUCIBILITY.md", "\n".join([
        "# Reproducing this model", "",
        f"- Code: `kabNath/vidimus`, commit `{record['git']['commit']}` (branch `{record['git']['branch']}` at the time,",
        f"  working tree clean: {not record['git']['dirty']}).",
        *record.get("code_notes", []),
        f"- Data: `Salesforce/wikitext`, `wikitext-103-raw-v1`, revision `{WIKITEXT_REVISION}`.",
        f"- Tokenizer: sha256 `{receipts['evaluate']['tokenizer']['sha256']}`, trained on the train split only.",
        f"- Hardware of the run: {record['environment'].get('device_name')}, torch {record['environment'].get('torch')},",
        f"  Python {record['environment'].get('python')}. Training took {record['metrics']['wall_hours']} h.",
        f"- Tokens seen: {record['metrics']['tokens_seen']:,} in {record['metrics']['steps_completed']:,} steps, "
        + ("seed recorded in the run receipt." if unsigned else "seed recorded in the signed record."),
        "", "```bash",
        *(record.get("reproduction") or [
            f"git checkout {record['git']['commit']}",
            "bash research/launch/run_overnight.sh          # corpus, tokenizer, pilot, train",
            "bash research/launch/run_posttrain_eval.sh     # verify, evaluate, export, document"]),
        "```", "",
        "**What to expect.** The run used performance mode, not deterministic mode, and non-determinism of order 1e-4 in",
        "loss was measured on this hardware. Identical weights are not expected; the test perplexity should come out close",
        "to the recorded one, and no tolerance for \"close\" was fixed in advance.",
        "",
        *([] if unsigned else [
            "The signing stages of that commit create a new key on each run. Do not use them to attest a reproduction:",
            "use a later commit, which signs only with a key listed beforehand."]),
        *(["", "## Environment", "",
            "The ladder receipt records no environment. The newest `pip freeze` on record before the run is"
            f" `{freeze.name if freeze else 'none'}`; packages may have changed between that freeze and the run, so it is",
            "shown as the best available evidence, not as the run's environment.", "", "```", env.rstrip(), "```", ""]
          if unsigned else
          ["", "## Environment of the training run (`pip freeze`, taken just before it)", "", "```", env.rstrip(), "```",
           "", "Post-training evaluation and the export ran later in the same environment with `transformers` 4.57.6,",
           "`safetensors` 0.8.0 and `tokenizers` 0.22.2 added or upgraded.", ""])]))

    write("PROVENANCE.md", "\n".join([
        "# Provenance status", "",
        "Three properties, kept apart:", "",
        "| property | status |", "|---|---|",
        *(["| integrity | the checkpoint matches the SHA-256 recorded in the run receipt; **no record was signed** |",
            "| signer identity | **none**: nothing was signed (decision D11 pending), nothing attributes these weights to anyone |",
            "| time | **declared only**: the dates are those of the run receipt; no third party vouches for any date |"]
          if unsigned else
          ["| integrity | the pretraining and post-training records are intact (hash and signature verify) |",
           "| signer identity | **not established**: both were signed with keys created in the process and listed nowhere |",
           "| time | **declared only**: no third party vouches for any date |"]), "",
        _statement_text(statement), ""]))

    for p in sorted(out.iterdir()):
        files[p.name] = sha256(p)
    (out / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in files.items()))
    return {"out": out.name, "files": files, "articles": len(titles), "title_rows": title_rows,
            "made_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def _ladder_record(run_dir: Path) -> dict:
    """The fields of a signed record that the package needs, taken from the unsigned receipt of a B2 ladder run."""
    r = json.loads((run_dir / "receipt.json").read_text())
    plan, code = r["plan"], r["plan"]["code"]
    return {
        "git": {"commit": code["commit"], "branch": "exp/b2-controlled-ladder", "dirty": code["dirty"]},
        "code_notes": [
            f"  `research/launch/ladder.py` at that commit has SHA-256 `{code['ladder_py_sha256']}` (recorded by the run).",
            "  The commit id is the one before DCO sign-off; signing rewrites ids, so after integration find the commit",
            "  whose `research/launch/ladder.py` has that SHA-256."],
        "environment": {"device_name": "not recorded by the ladder receipt", "torch": "not recorded", "python": "not recorded"},
        "metrics": {k: r[k] for k in ("wall_hours", "tokens_seen", "steps_completed")},
        "started_at": plan["started_utc"].replace("Z", "+00:00"),
        "reproduction": [
            f"git checkout {code['commit']}   # or its signed-off successor, see above",
            f"python -m research.launch.ladder run {plan['rung']} {plan['seed']} --anchor-rerun",
            "bash research/launch/run_posttrain_eval.sh     # verify (--allow-unsigned), evaluate, export, document"],
    }


def _export_check_text(receipt: dict | None) -> str:
    if receipt is None:
        return "not checked: no export-check receipt (research/posttrain/check_export.py) was given"
    t = receipt["tensors"]
    same = t["tensors"] - len(t["different"]) - len(t["missing"])
    ppl = receipt["test_perplexity_from_export"]["perplexity"]
    return (f"the export was compared with the checkpoint separately: {same} of {t['tensors']} tensors bit-identical, "
            f"test perplexity {ppl:.3f} on CPU in float32 against the recorded value")


def _statement_text(statement: dict | None) -> str:
    if statement is None:
        return "No retrospective statement covering these files was given. They are identified by their SHA-256 below."
    if statement.get("signature"):
        return ("A retrospective statement covering these files was prepared and **signed**. Check it, and whether its key"
                " was listed beforehand, with `python -m research.tracking.reattest verify`.")
    return ("A retrospective statement covering these files was prepared and is **not signed**: no key has been chosen.\n"
            "Until it is, these files are identified by their SHA-256 below and nothing else.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--licence-text", type=Path, required=True)
    ap.add_argument("--downstream", type=Path, help="JSON list of one-line results to state in the card")
    ap.add_argument("--export-check", type=Path, help="receipt of research/posttrain/check_export.py for this export")
    ap.add_argument("--statement", type=Path, help="retrospective statement (research/tracking/reattest.py), signed or not")
    a = ap.parse_args()
    downstream = json.loads(a.downstream.read_text()) if a.downstream else []
    load = lambda p: json.loads(p.read_text()) if p else None  # noqa: E731
    print(json.dumps(build(run_dir=a.run_dir, work=a.work, out=a.out, licence_text=a.licence_text,
                           downstream=downstream, export_check=load(a.export_check),
                           statement=load(a.statement)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
