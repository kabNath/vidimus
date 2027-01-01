# Changelog

All notable changes to Vidimus will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `vidimus.audit.manifest`: signed expected and completion manifests, and `reconcile()`, which detects omitted, added, duplicated, substituted or reordered results, wrong counters and dates out of order. The report separates signature validity from trust in the signer, complete evidence from a successful run, and a declared date from a proven one. An input that was not supplied is reported as not checked. The dates and the status remain the signer's declarations. **Not independently reviewed.**
- `vidimus.audit.trust`: trust lists that keep expiry and revocation apart. A signature by an expired or revoked key needs a verified time proof bound to the content; no proof verifier ships with the library. **Not independently reviewed.**
- The independent verifier (`verifier/`) reads run manifests, with test vectors shared with the library (`verifier/examples/manifests.json`). It does not evaluate key expiry, revocation or time proofs. **Not independently reviewed.**
- `vidimus.service` (token-authenticated application factory) and an authenticated OTLP receiver in `vidimus.observability`, bounded in body, span and attribute size. `vidimus.receivers.otlp` is unchanged and still has no authentication. **Not independently reviewed.**
- `vidimus.metrics`, `vidimus.optimize`, `vidimus.federate`, `vidimus.neurosym`, and the experimental `research/` tree (not covered by CI).
- Experimental, not covered by CI: `research/adapt/replicate.py` re-scores the B4 adapters on the CPU without opening the sealed test; `research/posttrain/check_export.py` compares a SafeTensors export with its checkpoint.
- Experimental, not covered by CI: `research/posttrain/release.py` assembles a local model package that is marked as not authorised for publication: corrected model card with `model-index`, tokenizer and generation configuration (no `token_type_ids`), attribution, proposed licence, checksums. Nothing is published.

### Changed
- `attest()` raises `TypeError` when `judges` mixes names and `Judge` objects, instead of failing later.

### Changed (governance; no change to the library's behaviour)
- The contribution policy describes the project as it is: one maintainer, no independent review of cryptographic code so far, AI assistance declared and never counted as a review. It replaces a two-maintainer approval that could not take place. Requirements for cryptographic changes are extended, with a 24-hour delay before merge.
- Pull requests are merged with merge commits. The documentation said "squash", which was never done.
- The DCO sign-off is checked in CI for new commits (`.github/workflows/dco.yml`). It is not retroactive; see `docs/GOVERNANCE_TRANSITION.md`.
- Vulnerabilities are reported through GitHub's private reporting.
- `make check` runs the same checks as CI. `make publish` and `make publish-test` no longer upload from a laptop: releases go through `release.yml` and its approval.
- CI: the ARM64 Python 3.11 job runs on `macos-26`.

### Removed
- References to a domain, email addresses, a GitHub organisation and a Discord server that the project does not have.

### Fixed
- `vidimus.neurosym` verdicts (symbolic solver only; the language-model arm is still a stub):
  - A SHALL NOT numeric bound produced by `extract()` ("shall not exceed 50") was treated as advisory, so an exceeded bound was reported CONFORMANT. It is now enforced like a SHALL.
  - A requirement stated twice no longer establishes itself: two copies of an undeclared SHALL were reported CONFORMANT; they are now INDETERMINATE.
  - Requirements that conflict under different conditions that both hold are reported as a contradiction (INDETERMINATE), like the same-condition case, instead of NON_CONFORMANT.
  - `== v` together with `!= v` is detected as an empty interval.
  - A rule already discharged by the declared facts (a false premise, a declared consequent, an impossible or self-implying condition) is no longer reported as undecided when another of its premises is undeclared.
  - `solve()` branches on every symbol in the clauses, not only on the symbols passed to it; a formula over an unlisted symbol was reported unsatisfiable. `evaluate()` was not affected.
- The solver is checked in `tests/` against an independent truth-table reference (exhaustive small formulas, seeded random 3-SAT up to 12 variables), and 43 more hand-written cases are tested. The original 30 benchmark cases are unchanged and still pass.

## [0.1.0a4] — 2026-12-21

First release published to PyPI, under the distribution name `vidimus-audit`.

### Changed (packaging)
- The PyPI distribution is renamed from `vidimus` to **`vidimus-audit`**. The name
  `vidimus` on PyPI is held by an unrelated project (`TheAxiomFoundation/vidimus`), so the
  documented `pip install vidimus` installed the wrong package. Install with
  `pip install vidimus-audit`; extras become `vidimus-audit[otel]`, `vidimus-audit[onchain]`
  and so on.
- **Nothing else moves.** The import package stays `vidimus`, the console script stays
  `vidimus`, the repository keeps its name, and `$VIDIMUS_HOME` and every other environment
  variable are unchanged. Existing code and existing stores keep working untouched.

## [0.1.0a3] — 2026-10-06

### Added
- `verify(attestation, trusted_keys=...)` and `vidimus verify --trusted-key / --trusted-keys-file`: pin the issuer key (fingerprint or hex public key). A pinned verification fails if the issuer is not listed.

- `Attestation.merkle_scheme` (`"rfc6962-v1"` | `"legacy-duplicate"`). New attestations are `rfc6962-v1` and the field is covered by the signature (it cannot be downgraded). Files without the field are loaded as `legacy-duplicate`, still verify (the field is left out of their signed bytes and anchor hash), recompute their root with the old rule in `verify --traces`, and make `verify` warn. `prove` refuses legacy attestations.

### Changed (behaviour)
- Default store is now a persistent DuckDB file per workspace (`<home>/workspaces/<workspace>/traces.duckdb`; `$VIDIMUS_HOME` overrides `~/.vidimus`). `init(store="memory")` or `VIDIMUS_STORE=memory` keeps the ephemeral store. `duckdb>=0.10` is now a **core dependency** (the `[duckdb]` extra stays as an alias); if the import fails anyway it falls back to memory with a `RuntimeWarning`.
- `vidimus init` remembers the workspace (`<home>/config.json`) and no longer wipes existing traces; use `vidimus init --reset [--yes]`. `attest`, `prove` and `export` now work across terminals.

### Documentation
- README: replaced the absolute claim that no other tool proves integrity; added a "Known limitations" section (key pinning, garbage-in/garbage-out, shared judge bias, optional checks, in-process store).

### Breaking
- `MerkleTree` now follows RFC 6962 (split at the largest power of two < n) instead of duplicating the last node. **Merkle roots change for any trace count that is not a power of two**, so attestations generated by earlier versions will not recompute with this version. The old rule also made `[a,b,c]` and `[a,b,c,c]` collide.
- `verify_inclusion()` now returns `False` when `leaf_index >= tree_size` or when the path length is not the one required for that index and tree size. Inclusion proofs have variable length (RFC 6962 audit paths).

- `vidimus verify --traces <export>`: recomputes the Merkle root over the exported traces (JSONL or JSON array) and compares it to the signed root; `vidimus.audit.attest.verify_traces()` is the library equivalent.
- `vidimus verify --check-anchor --rpc-url <url>`: checks the on-chain anchor (needs `vidimus[onchain]`); fatal if not found or if block/tx/chain differ from the report.
- `vidimus export --against report.json`: writes the traces covered by an attestation, as input for `verify --traces`.

### Fixed
- `vidimus verify` printed "Merkle root matches N traces" and an on-chain anchor line without checking either. It now reports `not checked` unless `--traces` / `--check-anchor` ran, and exits non-zero on a mismatch.
- `vidimus prove` double-hashed leaves (`sha256(canonicalize(trace))` fed into a tree that hashes again), so it never reproduced the root signed by `attest` and always failed. Both now share `vidimus.audit.attest.leaf_bytes(trace)`.
- The CLI crashed with `UnicodeEncodeError` on terminals whose encoding is not UTF-8 (e.g. Windows cp1252). Glyphs (check mark, ellipsis, arrows, kappa...) now fall back to ASCII in that case; UTF-8 output is unchanged.
- Files written/read by the CLI and config (`settings.json`, attestations, exported traces) now use explicit UTF-8 with `\n` line endings instead of the platform default, so non-ASCII data round-trips identically on Windows. The canonical form itself (`vidimus.audit.canonical`) was already locale-independent and is unchanged: no canonical bytes change, previously signed attestations are unaffected. The Windows test failure was a test harness bug (locale encoding of the Node pipe); canonical bytes and SHA-256 are now pinned by golden vectors shared by the Python and Node suites.
- `AnthropicJudge` no longer passes `temperature` as a typed argument (recent `anthropic` SDKs removed it); it is sent as raw request body and dropped automatically if the model rejects it. Typing of `OllamaJudge` payload and Fleiss' kappa arrays fixed so `mypy src/vidimus` passes.

### Fixed (post-merge)
- CI toolchain bounds: `constraints-dev.txt` caps mypy, ruff, anthropic, numpy and requests; CI installs with `-c constraints-dev.txt`.
- Tests for the `AnthropicJudge` temperature fallback (sent via `extra_body`, dropped once if the model rejects it, not counted as a retry).

### Changed
- Test count: **204** passing tests (`pytest`, measured 2026-10-19; the 0.1.0a2 entry below reports its own count at that release)
- `verify()` without `trusted_keys` now returns the warning "issuer key not pinned: signature proves integrity, not identity".

## [0.1.0a2] — 2026-05-17

Implementation completeness milestone. Every component promised in the README is now backed by working code — no more stubs masquerading as features.

### Added

**Real LLM judges** (`src/vidimus/audit/judges.py`)
- `OpenAIJudge`: GPT-4o / GPT-4 / any OpenAI chat model with structured JSON output, exponential retry, lazy SDK import
- `AnthropicJudge`: Claude Sonnet / Haiku via the Messages API, same retry semantics
- `OllamaJudge`: local OSS models (Llama 3, Mistral, etc.) over HTTP, no API key needed
- Shared judge prompt template for consistent scoring across backends
- Response parser handling strict JSON, markdown-fenced JSON, and regex fallback

**DuckDB persistent storage** (`src/vidimus/storage/duckdb_store.py`)
- Full SQL schema with indexes (traces, merkle_checkpoints)
- Same interface as `InMemoryStore`, drop-in replacement
- Context manager support
- 13 new tests covering CRUD, time-window filtering, checkpoints

**OpenTelemetry HTTP receiver** (`src/vidimus/receivers/otlp.py`)
- FastAPI server listening on port 4318 (OTel standard)
- Full OTLP/JSON parser: resource spans → scope spans → span groups by trace_id
- Health endpoint at `/health`
- Drop-in alongside Opik, Langfuse, LangChain, raw OTel SDK

**On-chain anchoring** (`src/vidimus/audit/anchor.py`)
- `OnchainAnchorer` for EVM chains (BNB, Ethereum, Base, Sepolia, custom)
- web3.py-backed `anchor()` and `verify_anchor()` methods
- Deterministic anchor hash excluding the signature field
- Default RPC URLs for common networks

**New CLI commands**
- `vidimus prove <trace_id> --against report.json` — Merkle inclusion proof
- `vidimus serve --port 4318` — start the OTLP HTTP receiver

**Real integration examples**
- `examples/opik_integration.py` — dual decoration with `@opik.track` + `@vidimus.audit`
- `examples/langchain_integration.py` — LangChain QA chain instrumented with Vidimus
- `examples/rag_production.py` — sentence-transformers + FAISS + Ollama production RAG

**Optional dependency extras** (`pyproject.toml`)
- `vidimus[openai]`, `vidimus[anthropic]`, `vidimus[ollama]`
- `vidimus[duckdb]`, `vidimus[otel]`, `vidimus[onchain]`
- `vidimus[rag]`, `vidimus[all]`

### Changed
- Test count: **68 → 136** passing tests
- All `# TODO v0.2:` markers removed; every promise is now backed by code
- pyproject.toml URLs point to `github.com/kabNath/vidimus`
- Badge configuration in README updated (PyPI placeholder replaced with static version badge)

### Fixed
- `build_judges()` now accepts pre-instantiated `Judge` instances in addition to identifier strings
- OTLP receiver correctly handles empty `parentSpanId` (treats as `None`)

## [0.1.0a1] — 2026-05-15

Initial public alpha release of Module A.

### Added
- RFC 8785 canonical JSON serializer
- RFC 6962 SHA-256 Merkle tree with inclusion proofs
- Ed25519 key generation, signing, and verification
- Bootstrap confidence intervals (vectorized numpy)
- Cohen's kappa, Fleiss's kappa, Krippendorff's alpha
- Pydantic v2 schemas
- Deterministic `StubJudge`
- `attest()` orchestrator and `verify()` with fatal/warning separation
- `@vidimus.audit` decorator and `vidimus.trace()` context manager
- Thread-safe in-memory trace store
- CLI: `init`, `version`, `keys generate|list`, `attest`, `verify`
- `VidimusAnchor.sol` smart contract source
- Docker multi-stage build
- 68 tests, CI workflow

[0.1.0a2]: https://github.com/kabNath/vidimus/compare/v0.1.0a1...v0.1.0a2
[0.1.0a1]: https://github.com/kabNath/vidimus/releases/tag/v0.1.0a1
