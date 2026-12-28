# Release preparation of the Project 1 models (B9, B10)

**Not authorised for publication.** Nothing described here has been uploaded, pushed, tagged or published. The licence below is a
proposal, not a decision, and not legal advice. Prepared 24–25 Dec 2026 on the branch `feat/release-preparation`.

No model was trained for this document. Every figure below comes either from a receipt of the original runs or from a check that
only reads saved weights on the CPU.

Paths are relative to the experiment working directory (`$AIB_WORK`). The outputs of this preparation are in
`release-prep-20261224/`.

## 1. What was checked, and the result

| check | tool | result |
|---|---|---|
| SafeTensors export against the checkpoint | `research/posttrain/check_export.py` | **148 of 148 tensors bit-identical**, none missing, none unexpected (the tied head is not stored) |
| Test perplexity of the export, loaded by `transformers` alone | same | **31.843** on CPU in float32, against **31.849** recorded on the GPU under bf16 autocast: −0.00018 nats (−0.005 %), same 291,643 tokens in 285 windows of 1,024. Not identical, as expected: the device and precision differ |
| B4: do the six saved weight files give the recorded scores? | `research/adapt/replicate.py` | **6 of 6 identical**, in total and per task, on the same 200 validation items. The sealed test was not opened |

The B4 receipt names no digest of the weights. The replication is what now links each weight file to its score. It was run after the
fact on files that could have been replaced in between. It shows that these files give these scores. It does not show that they are
the files the original run wrote.

## 2. B4 results, unchanged, and a paired comparison that was not possible before

Validation items, n = 200, one seed, 95 % Wilson intervals:

| variant | correct | accuracy | interval |
|---|---|---|---|
| with continued pretraining, full fine-tuning | 78 | 39.0 % | [32.5, 45.9] |
| with continued pretraining, LoRA | 78 | 39.0 % | [32.5, 45.9] |
| with continued pretraining, QLoRA | 74 | 37.0 % | [30.6, 43.9] |
| without, full fine-tuning | 73 | 36.5 % | [30.1, 43.4] |
| without, LoRA | 92 | 46.0 % | [39.2, 52.9] |
| without, QLoRA | 91 | 45.5 % | [38.7, 52.4] |
| majority-class baseline | 159 | 79.5 % | [73.4, 84.5] |

**The gate still fails: every variant is below the baseline, with disjoint intervals.** Nothing here changes that.

The original run kept only per-task totals, so the variants could only be compared by marginal intervals, and no pair was
separated. The replication keeps the answer to each item. That allows the paired test that `research/adapt/phases.py` already
implemented before these answers existed: exact McNemar, with Holm correction over the 15 pairs, α = 0.05
(`release-prep-20261224/b9/replication/b4_paired_comparison.json`).

**Six of the fifteen pairs differ after correction.** In each of them, LoRA or QLoRA without continued pretraining does better than
one of three variants: full fine-tuning without continued pretraining, full fine-tuning with it, or QLoRA with it. The other nine pairs
do not differ. That includes both pairs that set LoRA with continued pretraining against the two variants without it (p = 0.009 and
0.015, above their Holm thresholds).

How far this goes:

- **Exploratory.** The test was written beforehand, but this comparison was not pre-registered for this run. One seed, so it says
  nothing about training variance.
- It concerns 200 validation items of rule-generated tasks, on a 98M model that sits below a trivial baseline. It is not evidence that
  any method is better in general, or that any variant is useful.
- It agrees with B3: continued pretraining degraded the general loss by 18.2 % against a 5 % budget, so the "with" variants started
  from a worse model. It does not separate the effect of continued pretraining from that of the method.
- Two observations on the raw answers. Full fine-tuning and LoRA with continued pretraining have the same total but disagree on
  44 items (22 each way): equal totals are not equal behaviour. LoRA and QLoRA without continued pretraining disagree on one item only.

## 3. B9: the attestations

Moved to `docs/B9_ATTESTATIONS.md`, which comes with the key-handling change in its own pull request (branch
`feat/b9-signing-keys`), because `CONTRIBUTING.md` requires a dedicated pull request for cryptographic changes. In short: the
six historical records are intact; signer identity and time are established for none; the retrospective statement is prepared
and unsigned.

## 4. B10: the package for the pretrained model

### 4.1 The package, assembled locally (25 Dec)

`research/posttrain/release.py` builds `release-prep-20261224/package-pretrained/` from the run's receipts and its export. It never
copies the training checkpoint. It refuses an existing folder, and it refuses to write or copy a text file that contains an absolute
path of a local machine (WSL drives, home folders, `/root/`, `/tmp/`, Windows profiles); the copied model file is binary and is
checked by hash only. The export check and the state of the retrospective statement are read from their receipts (`--export-check`,
`--statement`), not written into the code; an export-check receipt about another export is refused. The `pip freeze` shown is the
newest one taken before the run started. Two builds in a row gave byte-identical files, and a rebuild after these changes gave the
same files again.

| file | content |
|---|---|
| `model.safetensors`, `config.json`, `tokenizer.json` | copied from the export and checked by hash. `model.safetensors`: 393,716,352 bytes, sha256 `359983f1…` |
| `tokenizer_config.json`, `special_tokens_map.json` | new, see below |
| `generation_config.json` | new: greedy, `max_length` 1024, no end token |
| `README.md` | the model card, with `model-index` metadata (test perplexity, dataset revision, split) |
| `ATTRIBUTION.md` | the dataset, its authors, the Wikipedia licence history, the changes, and the 28,231 article titles with links |
| `LICENSE.proposed-CC-BY-SA-4.0.txt` | the CC BY-SA 4.0 legal code, headed "proposed licence, not decided" |
| `eval_results.json` | the test perplexity, validation, contamination, and the downstream results, the negative ones included |
| `REPRODUCIBILITY.md` | commit, data revision, tokenizer hash, hardware, commands, the training run's `pip freeze`, what to expect |
| `PROVENANCE.md` | integrity, identity and time, kept apart |
| `NOT_AUTHORISED_FOR_PUBLICATION.txt` | what the owner must decide first |
| `SHA256SUMS` | every file above |

**Checked with `transformers` 4.57.6, from the package folder alone:**

- the tokenizer round-trips a sentence;
- the model loads and generates;
- the card's front matter is valid YAML;
- the checksums verify;
- a batch padded on the right gives the same logits as the unpadded sequence, within 1e-5.

**Tokenizer configuration, and a defect it avoids.**

- The only special token is `<|endoftext|>`, and **the training stream never contained it**: the whole train text was encoded as
  one stream. So no beginning or end token is declared. `<|endoftext|>` is declared as padding only, and padding is masked.
- Without `model_input_names`, `PreTrainedTokenizerFast` also returns `token_type_ids`. GPT-2 adds those to every position through
  the token embedding. Measured on this model, this moved the logits by up to 9 and changed the argmax. The configuration declares
  `["input_ids", "attention_mask"]`.
- The export of 22 Dec has no tokenizer configuration at all, so anyone loading it with `AutoTokenizer` would hit this defect.

**Article titles.** A title is a top-level heading with an empty row on each side, in the raw parquet files. That gives
28,472 title rows and 28,231 distinct titles. WikiText-103 announces 28,475 training articles. Taking every heading (29,444) would
have counted rows of tables such as "Position ; GP".

### 4.2 Card defects (`research/posttrain/cards.py`), corrected

| defect | correction |
|---|---|
| the token count printed was the budget, formatted `487965484.0000` | the card now shows tokens seen, 487,882,752, with the budget beside it |
| the commit was a placeholder | the commit now comes from the signed record: `a5a9ec4…` |
| no `model-index` | written, only from a measured result |
| the licence text was wrong about its source | corrected (§4.4), and the weights' licence is marked "proposed, pending the owner's decision" |
| the experiment report contained the absolute path of the run | it now names the run only |
| the report said "ephemeral signing key unless a persistent one was configured" | it now states that this run's key is listed nowhere |
| | `test_release_package.py` covers each correction |

### 4.3 Figures for the card, including the negative ones

- Test perplexity **31.849**: cross-entropy 3.4610 nats over 291,643 tokens, 285 non-overlapping windows of 1,024, measured on the
  GPU. The export reproduces it on the CPU at 31.843.
- Validation loss: best 3.4906 at step 4,400, final 3.4991. The published weights are the **final** checkpoint. The best one was not
  kept.
- Contamination: 6.325 % of test 13-grams also occur in train, [5.996, 6.671]. That is 20,000 sampled out of 241,199.
- One seed.
- Downstream results, all negative or blocked:
  - B3 failed its gate.
  - B4: six variants at 36.5–46.0 % against a 79.5 % baseline. 89.1 % of the task 13-grams [88.8, 89.4] also occur in the pretraining corpus, as expected since the tasks are drawn from it; the train, validation and test splits share no source document.
  - B5 blocked.
  - B6: 30 of 30 on hand-written cases by the symbolic reasoner. The model arm is a stub.
  - B7 inconclusive, no localisation.
- B8, measured on an RTX 4090:
  - prefill up to 148,163 tokens/s;
  - decode 2.66 ms/token without a KV cache;
  - nf4: 3.88× smaller, NLL +0.0338, 0.28× prefill speed;
  - bf16: 2× smaller, NLL +0.0006.
  - Both NLL figures come from 4,096 validation tokens (4,080 predicted positions, as the receipt's verdict text says).

### 4.4 Data provenance and licence

**Training data.** The four WikiText-103 raw parquet files used are byte-identical (SHA-256) to the files of `Salesforce/wikitext`
at revision `b08601e04326c79dfdd32d625aee71d232d685c3`. `train.txt` has sha256 `1f9f77ec…`.

The training split has **28,231 distinct article titles** (§4.1). `ATTRIBUTION.md` lists them with links.

The text comes from verified Good and Featured articles of English Wikipedia. Merity et al., arXiv:1609.07843.

**What the sources say.**

- The authors' page, archived 30 Sep 2016, says "available under the Creative Commons Attribution-ShareAlike License" **without a
  version**.
- Wikimedia's Terms of Use of that period, archived 2016, license text under **CC BY-SA 3.0** Unported and GFDL. Today the terms
  say CC BY-SA 4.0 and GFDL.
- The Hugging Face card's text says CC BY-SA 4.0. Its metadata says `cc-by-sa-3.0` and `gfdl`.
- So "4.0" is not what the source said in 2016. Creative Commons' compatibility page allows adaptations of BY-SA 3.0 to be licensed
  under BY-SA 3.0 or a later version.

**What is unsettled.** Whether model weights are "Adapted Material" is unsettled. Creative Commons' guidance on AI training says:
if models built on ShareAlike content are shared publicly, honouring ShareAlike means using the same CC licence; attribution can be
a link to the dataset.

Some Wikipedia text is available only under CC BY-SA, not under GFDL. Articles may also contain fair-use quotations.

**Derived data.** The B3 corpus is 4,701 WikiText documents selected by keyword (0.4 %). The 7,384 B4 tasks are generated by rules
from the same text. Both carry the same obligations. No 3GPP, ETSI or other standards text is in any model. The B6 cases are
hand-written.

**Proposal, for the owner to decide:**

- weights and tokenizer under **CC BY-SA 4.0**, with:
  - attribution: the dataset, its authors, the Wikipedia articles by title, with a link to their history;
  - a notice of the changes;
- code under Apache-2.0, as the repository already is;
- GFDL not offered.

Not legal advice.

## 5. Why B4, B9 and B10 stay open

| item | criterion, unchanged | met? |
|---|---|---|
| B4 | a fine-tuned variant whose interval lies above the majority-class baseline, on the validation items, then the sealed test once | **no**: every variant is below the baseline, with disjoint intervals |
| B9 | every Axis-B run attested (configuration, dataset hash, checkpoint hash, results) and verifiable | **no**: integrity holds for six records; identity and time for none; B6 and the B4 weights have no record |
| B10 | cards, licences, metadata, evaluation results, limits, authorised checkpoints, reproducibility | **no**: the package is prepared; the licence and the checkpoints are not decided; the adapted models have no card, deliberately (gates failed); reproduction from a clean checkout has not been run |
