# Pull request #6: prepared description and changelog entry

Prepared on 24 December 2026 for `feat/run-manifest`: the 41 commits up to `f75710f`, then the corrections to `reconcile()`, the trust module and the receiver that the maintainer required before the merge. Copying it to GitHub is the maintainer's step.

## Title

Run manifests, trust policy, service and evaluation modules, research tree

## Description

### Motivation

An attestation proves that a set of results was not altered. It does not prove that the set is whole: if a run silently drops an item, the signature and the Merkle root still verify over what is left. This pull request lets a run commit to what it will assess **before** it starts, and reconcile afterwards. It also separates key expiry from revocation, and moves code that a downstream signing service had duplicated into the library.

### Changes

94 files, about +25,000 lines, of which 14,582 in `research/` and 2,009 of generated test vectors.

**Security-relevant**

- `vidimus.audit.manifest`: signed expected and completion manifests; `reconcile()` runs twelve checks, each reported as passed, failed or not checked. It answers four questions separately: are the signatures valid, are the signers trusted, is the evidence complete, did the run declare success.
- `vidimus.audit.trust`: trust lists with validity window, expiry and revocation as distinct events. A declared issue date is not accepted as proof that a document predates the end of a key.
- `verifier/`: the independent verifier reads run manifests too, against test vectors shared with the library.
- `vidimus.service`: application factory with bearer-token authentication; refuses to start without a token unless told otherwise.
- `vidimus.observability`: authenticated OTLP receiver, bounded in body, span and attribute size. The older `vidimus.receivers.otlp` is unchanged and still unauthenticated.
- `vidimus.audit.attest`: refuses a mix of judge names and judge objects; otherwise typing only.

**Other**

- `vidimus.metrics`, `vidimus.optimize`, `vidimus.federate`, `vidimus.neurosym`.
- `research/`: 61 files, +14,582 lines. Experimental; its tests are not run in CI.
- `scripts/build_candidate.sh`, `scripts/validate_4090.sh`, `docs/INTEGRATION.md`.
- CI: the ARM64 Python 3.11 job runs on `macos-26`.

No breaking change is known. No existing signed format, canonical form or reference vector changes.

### Corrected before the merge

Each of these was reproduced by running the code, and has a regression test:

| Defect at `f75710f` | Now |
|---|---|
| A run whose expectation was signed after it ended was reported complete | The declared dates must be in order. The report says whether the commitment date is `declared` or `verified` by a time proof bound to the manifest; a caller can require the proof |
| A run declared `failed` was reported complete | `evidence_complete` and `execution` are separate; `complete` needs both |
| Any `committed_count` was accepted, and abstentions were ignored | `committed_count` must equal the expected count; abstentions are recounted from the verdicts |
| Without a trust list, any well-signed run passed `signatures_and_trust` | `signatures` and `signer_trust` are separate; without a list, trust is `not_checked` and the evidence is not complete |
| Manifests ignored key expiry and revocation | `trusted_keys` applies them |
| `trust.key_id_of` hashed the hex text of the key, so **a trust list naming any real Vidimus key was refused**. The tests used the same function on both sides | Same fingerprint as the rest of the library, pinned by a vector |
| A time claim whose `verified` flag was overwritten counted as a proof | Decided by type and token, not by the flag |
| An unknown field in a manifest was dropped silently; a malformed key raised | Refused; reported |
| `max_attribute_bytes` was announced and never applied; the body limit was applied after reading the whole body; some malformed input gave a 500; `/observability` was open | Applied while reading; refused with 4xx; token required |

**Incompatible with earlier commits of this branch** (never released): `signatures_and_trust` became `signatures` and `signer_trust`; `complete` is stricter; `reconcile()` needs `abstained_ids` and trusted keys to report complete evidence. The signed format is the same: manifests already signed still verify.

### Tests

| What | Result |
|---|---|
| CI on `f75710f` ([run 51563274501](https://github.com/kabNath/vidimus/actions/runs/51563274501)) | 11 of 11 jobs ran and passed. **It does not cover the corrections above**: see the checks of this pull request |
| Library suite with the corrections, locally, Linux, Python 3.12 | 486 passed |
| Same, Python 3.10 and 3.11 in containers without Node.js | 478 passed, 8 skipped (those that need Node.js) |
| Ruff, format, mypy strict, Node verifier, locally | clean |
| Python and JavaScript implementations of the reconciliation | agree on 24 written vectors and 400 random runs |
| Removing each of 19 protections in turn | the tests failed all 19 times |
| spec-conformance-agentic with this library: sidecar image, 12 integration tests, restart on a volume | passed locally, with a stand-in for the model |
| `research/tests` | **Not re-run.** Last reported: 269 passed, 5 skipped (CUDA) |
| GPU tests | **Not run** |
| Solidity contract | **Not tested.** Not modified here |

### Cryptographic risk analysis

What an attacker or a mistake could do, and what stops it:

| Threat | Protection | Test |
|---|---|---|
| Results dropped, added, duplicated or reordered | reconciliation against the signed expectation | `test_omission_…`, `test_surplus_…`, `test_duplicate_masking_an_omission_…`, `test_reordering_…` |
| Text replaced under a kept identifier | digest binds each identifier to its text | `test_text_substituted_under_a_kept_id_is_caught` |
| Manifest altered, or taken from another run | signature, hash reference and binding fields | `test_tampered_body_…`, `test_swapped_expected_manifest_…`, `test_binding_field_mismatch_…` |
| Signature by another key | key fingerprint and trust list; without a list the evidence is not complete | `test_signature_from_another_key_…`, `test_valid_signatures_without_a_trust_list_…` |
| Expectation written after the results | order of the declared dates; time proof if required | `test_dates_out_of_order_…`, `test_proofs_that_do_not_count_…` |
| Failed run presented as complete | `execution` is part of `complete` | `test_complete_evidence_of_a_run_that_did_not_succeed` |
| False counters | equality with the expectation, recount of abstentions | `test_counters_that_do_not_agree_are_caught` |
| Backdating with a stolen expired or revoked key | a verified time proof bound to the content is required | `test_a_declared_date_alone_does_not_beat_a_revocation`, `test_a_declared_pre_expiry_date_…` |
| A genuine time proof for another document | the proof names the hash it covers | `test_a_proof_for_another_document_is_refused` |
| Silent change of the signed payload | pinned vectors | `tests/test_payload_characterisation.py` |

### Known limits

1. **The order of commitment and assessment is not proven.** The dates are written by the signer, who can write any date. A verified time proof shows that the commitment existed at an instant; when the assessment began is still the signer's word. In practice the order rests on the component that stores the manifests: the spec-conformance-agentic sidecar accepts one expectation per run, never revises it, and refuses a completion without it.
2. **`status` is declared by the signer.** Nothing verifies that a run declared `complete` ran correctly.
3. No time-proof verifier ships with the library. Without one, every signature by an expired or revoked key is refused, including genuine old ones, and `commitment_time` is always `declared`.
4. Text hashes, abstentions and the Merkle root are compared with what the caller supplies. A caller that lies to `reconcile()` gets a false report.
5. `trusted_key_ids` pins identities only. Use `trusted_keys` to apply expiry and revocation.
6. Complete evidence means that every item the extractor committed to was accounted for. It does not mean that the extractor found every item, nor that any verdict is right. A run that committed to nothing is complete, trivially.
7. A key that is stolen and not yet revoked can sign anything. Code running in the same process can forge a time proof.
8. The independent verifier does not evaluate key expiry, revocation or time proofs. It and the library were written with the same AI tool: their agreement rules out some mistakes, not a shared misunderstanding.
9. Canonical JSON follows the RFC 8785 style, not the strict RFC (see README, "Known limitations"). Changing it would invalidate existing attestations.
10. `vidimus.receivers.otlp` and `vidimus serve` still have no authentication and bind `0.0.0.0` by default. They are on `main` already; changing them breaks existing deployments and belongs in its own pull request.

### AI assistance

Written with Claude (Anthropic). 39 of the 40 non-merge commits up to `f75710f` have the tool as recorded author, and the corrections were written with it; the maintainer directed the work. This description and the risk analysis were also prepared with it. None of this is a review.

### Review status

- [x] **Not independently reviewed.** Do not rely on it for sensitive production use.

### Policy

This pull request predates the current contribution policy. What it meets and does not meet is recorded in `docs/GOVERNANCE_TRANSITION.md`. It is merged with a merge commit; its commits are not rewritten.

## Changelog entry

In `CHANGELOG.md`, under `## [Unreleased]`.
