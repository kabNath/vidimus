# Research tests in CI: evaluation and proposal

Status: **proposal, not implemented.** CI does not run `research/tests` today. This document
classifies the files, records what was measured locally, and proposes a job the maintainer
can decide on. It changes no workflow.

## Why not run `research/tests` as a whole

Some research tests run optimiser steps or build large models, and the CUDA tests use a GPU
when one is present. The rule for this repository is that no test run starts a training run,
so a CI job must name the files it runs instead of collecting the directory.

## Classification

Each file was read before being classified. "Optimiser steps" means a few steps on a toy
model (tens of thousands of parameters at most) with synthetic data in `tmp_path`, on CPU,
lasting seconds; it is not a training run in the sense of the experiment protocols, and the
four files already known to be safe include such steps.

| File | Needs torch | Optimiser steps | GPU | External data / network | Run locally here |
|---|---|---|---|---|---|
| `test_neurosym.py` | no | none | no | none | yes |
| `test_corpus_and_bpe.py` | no | none (fits a BPE merge table on committed `research/testdata/mini_corpus.jsonl`) | no | none | yes |
| `test_bpe_reference_conformance.py` | no (needs `tokenizers`; skipped if absent) | none (BPE merges on 7 inline sentences) | no | none | yes |
| `test_experiment.py` | no | none | no | none | yes |
| `test_adapt_phases.py` | no (imports torch only inside a CUDA branch it does not reach) | none | no | none | yes |
| `test_adapt_device.py` | yes | none | 5 tests marked `skipif(not cuda)` | none | yes, GPU hidden |
| `test_attest_pretraining.py` | yes | 3 steps, toy model | no | none | yes |
| `test_trainer.py` | yes | up to 4 steps, toy model (d=32, vocab 64) | no | none | **no** (see below) |
| `test_numerics_and_sanity.py` | yes | 1 AdamW step on a toy model (d=16) | no (`sweep_backends` records CUDA availability only) | none | **no** |
| `test_infer.py` | yes | none (timing and quantisation of a 2-layer, 64-dim model) | no | none | **no** |
| `test_interp.py` | yes | none on the language model; fits linear probes on activations of untrained toy models, up to 99 permutations | no | none | **no** |
| `test_config_param_counts.py` | yes | none; builds the 30M/57M/124M benchmark models to count parameters (about 0.5 GB of RAM each) | no | none | **no** |

"Run locally here: no" means the file was classified by reading only. Running it was not
authorised during this evaluation, so its duration is unknown and must be measured once by
the maintainer before it is added to any job.

None of the twelve files downloads anything, calls a paid API, reads a corpus outside the
repository or writes outside `tmp_path`.

## Measurements (local, CPU, GPU hidden with `CUDA_VISIBLE_DEVICES=""`)

| Set | Result | Duration |
|---|---|---|
| `test_neurosym`, `test_corpus_and_bpe`, `test_bpe_reference_conformance`, `test_experiment`, `test_adapt_phases` in the dev environment, **without torch or tokenizers installed** | 96 passed, 1 skipped (the `tokenizers` cross-check) | 0.5 s in pytest |
| `test_neurosym`, `test_corpus_and_bpe`, `test_bpe_reference_conformance` | 74 passed | 1.3 s in pytest, 3.9 s wall |
| `test_adapt_phases`, `test_adapt_device`, `test_attest_pretraining`, `test_experiment` | 70 passed, 5 skipped (CUDA) | 14.7 s in pytest, 18.8 s wall |

Environment: Python 3.12.3, torch 2.6.0 (CUDA build, GPU hidden), numpy 2.2.1,
tokenizers 0.22.2.

`test_neurosym.py` is also the only test of `src/vidimus/neurosym`: run with coverage it
takes `neurosym/benchmark.py` from 0% to 97% and `neurosym/core.py` from 34% to 91%. Today
that code ships in the package with almost no coverage in CI.

## Cost of torch in CI

- The default PyPI wheel of torch on Linux is the CUDA build and pulls the `nvidia-*`
  wheels; installed here it takes 1.6 GB (torch) plus 2.7 GB (nvidia).
- The CPU-only wheel from `https://download.pytorch.org/whl/cpu` is roughly 175-200 MB
  compressed for Linux x86-64 (an estimate; not downloaded during this evaluation). With pip
  caching, install time is typically one to two minutes on a GitHub-hosted runner.
- The torch-free tier needs only `tokenizers` (a few MB) on top of the dev dependencies.

## Proposal

Two tiers, both in a **separate workflow** so that the existing `CI` jobs, their matrix and
their required checks are untouched:

1. **Tier 0, no torch** (a few seconds of tests): `test_neurosym`, `test_corpus_and_bpe`,
   `test_bpe_reference_conformance`, `test_experiment`, `test_adapt_phases`. Cheap enough for
   every pull request; verified to pass without torch.
2. **Tier 1, torch CPU** (under 20 s of tests plus the torch install): `test_adapt_device`,
   `test_attest_pretraining`. Candidates to add after a local timing
   run: `test_trainer`, `test_numerics_and_sanity`, `test_infer`. `test_interp` and
   `test_config_param_counts` should be timed first; they are the likeliest to be slow.

Constraints to respect if this is adopted:

- `tests/test_governance.py` requires every command of `ci.yml` to be run by `make check`.
  Adding these steps to `ci.yml` would therefore force torch on every local `make check`.
  A separate workflow file (for example `.github/workflows/research.yml`) avoids that, but it
  is then outside the `make check` parity on purpose; it should get its own Makefile target
  (for example `make research-tests`) and should not be listed as a required check until it
  has been stable for a while.
- Set `CUDA_VISIBLE_DEVICES=""` in the job so that a runner with a GPU behaves like one
  without, and the CUDA-only tests are skipped rather than run.
- List files explicitly; never `pytest research/tests`.
- Pin torch (e.g. `torch==2.6.0` from the CPU index) and `tokenizers` so a new release
  cannot silently change the numerics these tests compare.

A sketch, for review only (not committed as a workflow):

```yaml
name: Research tests (CPU, no training)
on:
  pull_request:
    branches: [main]
    paths: ["research/**", "src/vidimus/neurosym/**", "src/vidimus/audit/**"]
jobs:
  research-cpu:
    name: Research tests · CPU · no training
    runs-on: ubuntu-latest
    env:
      CUDA_VISIBLE_DEVICES: ""
      PYTHONPATH: .:src
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12", cache: pip }
      - run: |
          python -m pip install --upgrade pip
          pip install -c constraints-dev.txt -e ".[dev]" "tokenizers==0.22.2"
      - name: Tier 0 (no torch)
        run: >-
          pytest -o addopts="" -q
          research/tests/test_neurosym.py research/tests/test_corpus_and_bpe.py
          research/tests/test_bpe_reference_conformance.py research/tests/test_experiment.py
          research/tests/test_adapt_phases.py
      - run: pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
      - name: Tier 1 (torch CPU)
        run: >-
          pytest -o addopts="" -q
          research/tests/test_adapt_device.py research/tests/test_attest_pretraining.py
```
