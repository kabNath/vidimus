# Contributing to Vidimus

Thank you for considering a contribution. Vidimus is in alpha. Please read this document first, especially the sections on review, cryptographic code and the DCO sign-off.

- Repository: <https://github.com/kabNath/vidimus>
- Distribution on PyPI: `vidimus-audit`. Python module: `vidimus`.

## Who reviews what

**Vidimus is maintained by one person** ([@kabNath](https://github.com/kabNath)). This section says what that means, so that nobody mistakes the process for more than it is.

- Changes made by the maintainer are **not independently reviewed**, unless the pull request names the person who reviewed them.
- **A green CI is not a review.** It shows that the tests we thought of pass.
- **AI assistance must be declared** in the pull request. A review by an AI tool is a tool result. It is never an approval and never counts as an independent review.
- External contributions need the maintainer's approval before merge.
- When other maintainers join, a cryptographic change will require the approval of someone other than its author, and this document will be updated.
- **An independent review is indispensable before any sensitive production use.** To date no cryptographic change in this repository has had one.

An *independent review* is one by a person who did not write the change, who is named, and who has agreed to be named.

## What we particularly want help with

In rough order of impact:

1. **Cryptography review.** The Merkle tree (RFC 6962 convention), Ed25519 signing and canonical JSON are the trust foundation. If you spot a deviation from the specs, an unsafe default, or a side-channel concern, follow [SECURITY.md](SECURITY.md) rather than opening a public issue.
2. **Calibration methodology.** The bootstrap CI + multi-judge agreement pattern is opinionated. If you know better approaches (Bayesian intervals, judge debiasing, etc.), open an issue.
3. **OpenTelemetry exporter integrations.** Each LLM tracing tool exports OTel slightly differently. We want clean bridges for Opik, Langfuse, LangSmith, Phoenix, OpenLLMetry, and raw OTel SDKs.
4. **Documentation translation.** French and Mandarin are highest priority.
5. **Issue triage and reproduction.** Reproducing a bug report or adding a failing test is genuinely useful work.

## What we will probably reject

- New top-level features in Module A without an issue first. The v0.1 surface is intentionally small.
- Adding dependencies. Each new dependency is a supply-chain risk and a maintenance burden. The bar is high.
- Style refactors. We run `ruff` in CI; if it passes, we generally do not want diff churn.
- Performance optimizations without benchmarks demonstrating the improvement.

## Development setup

```bash
git clone https://github.com/kabNath/vidimus.git
cd vidimus
python -m venv .venv
source .venv/bin/activate
pip install -c constraints-dev.txt -e ".[dev]"
pre-commit install
make check
```

`make check` also needs Node.js, for the browser verifier.

## Workflow

1. Open an issue describing the change you want to make.
2. Wait for the maintainer to acknowledge it. We do not want you to invest hours on a pull request we cannot merge.
3. Fork, branch, implement. Sign off your commits (`git commit -s`, see [below](#dco-sign-off)).
4. Run `make check`. It runs the same checks as CI, on your platform and Python version only.
5. Open a pull request and fill in every section of the template.
6. The maintainer reviews it. Every required check must have **run and passed**: a cancelled, skipped or missing job is not a pass.
7. We merge with a **merge commit** (see [Merging](#merging)).

## Coding standards

- Python 3.10+. We use union syntax `X | Y` and `dict[str, int]` over `Dict[str, int]`.
- Type hints everywhere. `mypy` runs in strict mode and must pass.
- Public functions and classes have docstrings. Internal helpers should be self-explanatory or have a one-line comment.
- Tests for every new public function. We use `pytest`. Property-based tests via `hypothesis` are welcome for parsers and crypto code.
- No `print()` in library code. Use `logging` or, for the CLI, the existing `rich.Console`.

## Cryptographic and security code

### Scope

Any change to the behaviour of:

- Ed25519 signatures, SHA-256 hashing, Merkle trees, canonical JSON;
- key generation, storage, loading and fingerprints;
- attestations and their verification; expected and completion manifests; provenance checks;
- trust lists, expiry, revocation and time proofs;
- the independent verifier (`verifier/`, Node.js and browser);
- the Solidity contract (`contracts/`);
- authentication of any service or receiver, and any other integrity control.

In practice: `src/vidimus/audit/`, `verifier/`, `contracts/`, and the authentication code of the receivers and services. The scope follows the behaviour, not the path.

A change is **substantial** if it can alter what is signed, hashed, accepted or rejected, or who is trusted. Comments, formatting and type annotations are not. When in doubt, it is substantial.

### What a substantial change must contain

1. **A description** of the change and why it is needed.
2. **A risk and threat analysis**: who could exploit a mistake here, and how.
3. **Reproducible test vectors** (input → expected output) for every new code path.
4. **Positive and negative tests**, including the **rejection of altered data**: a changed byte, a wrong key, a missing or reordered element, as applicable.
5. **A justification for any change to an existing reference vector.** A golden value that changes means that old attestations may stop verifying: say which ones, and what users must do.
6. **A `CHANGELOG.md` entry.**
7. **The independent verifier passing** (`make verifier`), extended when the signed format changes.
8. **What the change protects against, and what it does not.**
9. **Its review status**: the name of the independent reviewer, or the words "not independently reviewed", in the pull request and in the changelog entry.

It goes in **its own pull request**, without unrelated changes.

### The 24-hour rule

At least **24 hours** must pass between the last substantial cryptographic commit of a pull request and its merge. The author then re-reads the whole diff and records it in the pull request. A new substantial commit restarts the delay.

**This is a cooling-off period, not an independent review**, and must not be described as one.

A fix for a vulnerability that is being exploited may be merged sooner. The pull request must say so, and the re-reading still takes place, afterwards.

## What CI does not cover

Stated so that a green check is not read as more than it is:

| Component | Status |
|---|---|
| `contracts/VidimusAnchor.sol` | **Not compiled, tested or analysed in CI.** No contract tests exist and no deployment is endorsed. The Python tests of the anchor client do not execute the contract. |
| Browser verifier (`verifier/`) | Runs under Node.js on Ubuntu with Python 3.12 only. Not tested in real browsers. |
| On-chain anchoring | Never exercised against a real chain in CI. |
| LLM judges (OpenAI, Anthropic, Ollama) | Tested against stand-ins. No real provider is called. |
| `vidimus.receivers.otlp` | Has no caller authentication and binds `0.0.0.0` by default. Do not expose it to an untrusted network. |
| macOS | Three Python/architecture combinations, not the full matrix. |
| Research code, where present | Its tests are not part of CI. |

If you extend the coverage, update this table in the same pull request.

## DCO sign-off

Contributions are accepted under the [Developer Certificate of Origin 1.1](https://developercertificate.org/). By adding this line to a commit message, you certify the statements of the DCO for that commit:

```
Signed-off-by: Your Name <you@example.com>
```

`git commit -s` adds it from your Git identity.

**A sign-off is not a cryptographic signature.** `git commit -s` is a written statement about your right to contribute. `git commit -S` signs the commit with a key. We require the first, not the second.

### What is required

- Every non-merge commit of a pull request to `main` carries a sign-off.
- Its address matches the author or the committer of the commit.
- **Only a person can sign off.** An AI tool or a bot cannot certify anything. When a tool is the recorded author of a commit, the person submitting it signs off, if they can truthfully certify it.
- Nobody signs off on behalf of someone else without their agreement.

The `DCO sign-off` check (`.github/workflows/dco.yml`, `scripts/check_dco.py`) verifies the form of these lines. It cannot verify that a statement is true, or that a person rather than a script typed it.

### From when

- Adopted on **24 December 2026**. In force from the moment the pull request that introduces this section is merged into `main`; the date of that merge commit is the reference.
- It is **not retroactive**. Commits that are ancestors of a SHA listed in [`.github/dco-baseline.txt`](.github/dco-baseline.txt) are out of scope: the history of `main` before this policy, and the commits of pull request #6 that existed when it was adopted. **None of them carries a sign-off, and we do not claim that they meet this requirement.**
- **No existing commit is rewritten** to add one. Commit SHAs are cited by pins, research receipts and other repositories.

The list is read from the target branch, so a pull request cannot exempt itself. It is not meant to grow.

[docs/GOVERNANCE_TRANSITION.md](docs/GOVERNANCE_TRANSITION.md) records what applies to the pull requests opened before this policy.

We may add a CLA in the future as the project matures; until then the DCO is sufficient.

## Merging

Pull requests are merged with a **merge commit**. Squash and rebase merges are not used, because they create new commits and would break:

- the commit SHAs cited in release notes, experiment receipts and attestations;
- the pins of dependent projects, such as [spec-conformance-agentic](https://github.com/kabNath/spec-conformance-agentic);
- the sign-offs and authorship of the individual commits.

`main` and release tags are never force-pushed, moved or deleted. Source branches may be kept. The matching repository settings are in [docs/GITHUB_SETTINGS.md](docs/GITHUB_SETTINGS.md).

## Licensing

By contributing you agree that your contributions will be licensed under Apache 2.0, matching the rest of the project.

## Questions

Open an [issue](https://github.com/kabNath/vidimus/issues).
