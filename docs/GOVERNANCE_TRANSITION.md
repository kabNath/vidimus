# Transition to the single-maintainer policy

Adopted on 24 December 2026; in force once the pull request that introduces it is merged. It replaces rules that were written down but never applied: approval by two maintainers for cryptographic code (there is one maintainer), squash merges (every pull request was merged with a merge commit), and a bot rejecting commits without a sign-off (there was none).

**Nothing below makes earlier work compliant after the fact.**

## Pull requests #1 to #5 (merged)

- No independent review took place. This includes #1, which rewrote the Merkle tree and changed the attestation format, although the policy of the time required two approvals.
- None of the 38 non-merge commits on `main` carries a DCO sign-off.
- They stay as they are. Their SHAs are cited elsewhere.

## Pull request #6 (`feat/run-manifest`, open at adoption)

It predates the policy and does not meet all of it:

| Requirement | Pull request #6 |
|---|---|
| One dedicated pull request per cryptographic change | **Not met.** It mixes manifests and trust code with service, metrics, neurosymbolic and research code. It is not split, because its commit SHAs are cited by research receipts and another repository. |
| DCO sign-off | **Not met** by its 40 non-merge commits up to `f75710f`, which are out of scope of the check. 39 of them have an AI tool as recorded author. Later commits, starting with the corrections to `reconcile()`, are in scope and need the maintainer's own sign-off. |
| Test vectors, negative tests, rejection of altered data | Present: `tests/test_manifest.py`, `tests/test_trust.py`, `tests/test_payload_characterisation.py`, and vectors in `verifier/examples/manifests.json`. |
| Reference vectors unchanged | Met: no existing vector was modified. |
| Independent verifier | Passes, and implements the reconciliation of run manifests. **It does not evaluate expiry, revocation or time proofs.** |
| Changelog entry | Present. |
| 24-hour delay | Applies. It restarts at the last substantial cryptographic commit: the corrections to `vidimus.audit.manifest` and `vidimus.audit.trust` that follow `f75710f`. |
| Review status | **Not independently reviewed.** |

Its description and changelog entry are prepared in [pull-requests/0006-run-manifest.md](pull-requests/0006-run-manifest.md).

If the maintainer can truthfully certify the DCO for that contribution as a whole, they may say so in their own words and sign off the merge commit. That is a statement made on that day. It does not turn the earlier commits into signed-off commits. Nobody else, and no tool, can make it for them.

## The pull request that introduces this policy

It was prepared with an AI tool, and its commits carry no sign-off, because the tool cannot give one. The check reports them and does not fail: the policy is not in force on the target branch yet. The maintainer may sign off the merge commit under the same conditions.
