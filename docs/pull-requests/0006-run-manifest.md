# Pull request #6: prepared description and changelog entry

Prepared on 24 December 2026 for `feat/run-manifest` at `f75710f`. Copying it to GitHub, and adding the changelog entry to the branch, are the maintainer's steps.

## Title

Run manifests, trust policy, service and evaluation modules, research tree

## Description

### Motivation

An attestation proves that a set of results was not altered. It does not prove that the set is whole: if a run silently drops an item, the signature and the Merkle root still verify over what is left. This pull request lets a run commit to what it will assess **before** it starts, and reconcile afterwards. It also separates key expiry from revocation, and moves code that a downstream signing service had duplicated into the library.

### Changes

88 files, +21,739 / −4. 41 commits, one of them a merge.

**Security-relevant**

- `vidimus.audit.manifest`: signed expected and completion manifests; `reconcile()` runs nine checks, each reported separately.
- `vidimus.audit.trust`: trust lists with validity window, expiry and revocation as distinct events. A declared issue date is not accepted as proof that a document predates the end of a key.
- `vidimus.service`: application factory with bearer-token authentication; refuses to start without a token unless told otherwise.
- `vidimus.observability`: authenticated and size-bounded OTLP receiver. The older `vidimus.receivers.otlp` is unchanged and still unauthenticated.
- `vidimus.audit.attest`: refuses a mix of judge names and judge objects; otherwise typing only.

**Other**

- `vidimus.metrics`, `vidimus.optimize`, `vidimus.federate`, `vidimus.neurosym`.
- `research/`: 61 files, +14,582 lines. Experimental; its tests are not run in CI.
- `scripts/build_candidate.sh`, `scripts/validate_4090.sh`, `docs/INTEGRATION.md`.
- CI: the ARM64 Python 3.11 job runs on `macos-26`.

No breaking change is known. No existing signed format, canonical form or reference vector changes.

### Tests

| What | Result |
|---|---|
| CI on `f75710f` ([run 51563274501](https://github.com/kabNath/vidimus/actions/runs/51563274501)) | 11 of 11 jobs ran and passed: lint and types, Ubuntu ×3, Windows ×3, macOS ×3, build |
| Library suite, locally, Linux | 393 passed |
| Ruff, format, mypy strict, Node verifier, locally | clean |
| `research/tests` | **Not re-run for this description.** Last reported: 269 passed, 5 skipped (CUDA) |
| GPU tests on these commits | **Not run** |
| Solidity contract | **Not tested.** Not modified here |

### Cryptographic risk analysis

What an attacker or a mistake could do, and what stops it:

| Threat | Protection | Test |
|---|---|---|
| Results dropped, added, duplicated or reordered | reconciliation against the signed expectation | `test_omission_…`, `test_surplus_…`, `test_duplicate_masking_an_omission_…`, `test_reordering_…` |
| Text replaced under a kept identifier | digest binds each identifier to its text | `test_text_substituted_under_a_kept_id_is_caught` |
| Manifest altered, or taken from another run | signature, hash reference and binding fields | `test_tampered_body_…`, `test_swapped_expected_manifest_…`, `test_binding_field_mismatch_…` |
| Signature by another key | key fingerprint and, **if supplied**, the trust list | `test_signature_from_another_key_…`, `test_untrusted_signer_…` |
| Backdating with a stolen expired or revoked key | a verified time proof bound to the content is required | `test_a_declared_date_alone_does_not_beat_a_revocation`, `test_a_declared_pre_expiry_date_…` |
| A genuine time proof for another document | the proof names the hash it covers | `test_a_proof_for_another_document_is_refused` |
| Silent change of the signed payload | pinned vectors | `tests/test_payload_characterisation.py` |

### Known limits

The first four were confirmed by running the code. They are not fixed here, and callers must handle them:

1. **`reconcile()` does not check time order.** A run whose expected manifest was signed *after* its completion is reported complete. "Committed before the assessment" holds only if the component that stores the manifests enforces it. The spec-conformance-agentic sidecar refuses a completion without a stored expectation.
2. **Without `trusted_key_ids`, `signatures_and_trust` passes** for any well-signed manifest. It then shows integrity, not who signed. (An empty list is rejected as expected.)
3. **`status` is not checked**: a run declared `failed` can be reported complete.
4. **`committed_count` is not checked** against the expected count. `abstention_count` is not examined either.
5. Completeness means that every item the extractor committed to was accounted for. It does not mean that the extractor found every item, nor that any verdict is right.
6. No time-proof verifier ships with the library. Without one, every signature by an expired or revoked key is refused, including genuine old ones.
7. A key that is stolen and not yet revoked can sign anything.
8. The independent verifier does not cover manifests or trust lists.
9. Canonical JSON follows the RFC 8785 style, not the strict RFC (see README, "Known limitations").
10. Some docstrings of `manifest.py` say eight checks; there are nine.

### AI assistance

Written with Claude (Anthropic). 39 of the 40 non-merge commits up to `f75710f` have the tool as recorded author; the maintainer directed the work. This description and the risk analysis were also prepared with it. None of this is a review.

### Review status

- [x] **Not independently reviewed.** Do not rely on it for sensitive production use.

### Policy

This pull request predates the current contribution policy. What it meets and does not meet is recorded in `docs/GOVERNANCE_TRANSITION.md`. It is merged with a merge commit; its commits are not rewritten.

## Changelog entry

To add to `CHANGELOG.md`, under `## [Unreleased]`:

```markdown
### Added
- `vidimus.audit.manifest`: signed expected and completion manifests, and `reconcile()`, which detects omitted, added, duplicated, substituted or reordered results. It does not check that the expectation was signed first, nor the declared `status`, and it checks the signer only if `trusted_key_ids` is given. **Not independently reviewed.**
- `vidimus.audit.trust`: trust lists that keep expiry and revocation apart. A signature by an expired or revoked key needs a verified time proof bound to the content; no proof verifier ships with the library. **Not independently reviewed.**
- `vidimus.service` (token-authenticated application factory) and an authenticated, size-bounded OTLP receiver in `vidimus.observability`. `vidimus.receivers.otlp` is unchanged and still has no authentication. **Not independently reviewed.**
- `vidimus.metrics`, `vidimus.optimize`, `vidimus.federate`, `vidimus.neurosym`, and the experimental `research/` tree (not covered by CI).

### Changed
- `attest()` raises `TypeError` when `judges` mixes names and `Judge` objects, instead of failing later.
```
