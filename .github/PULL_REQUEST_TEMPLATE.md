<!-- Thank you for contributing to Vidimus. Please fill out every section: an unfilled template is not a description. -->

## Motivation

Why is this change needed? Link the issue it addresses.

Fixes #

## Summary of changes

A clear description of what this PR does. Bullet points are fine.

-

## Breaking changes

- [ ] No breaking changes
- [ ] Yes, breaking changes (describe below and update `CHANGELOG.md`)

## How was this tested?

What you ran, where, and the result. Say what was **not** run. A cancelled or skipped job is not a result.

## Checklist

- [ ] I ran `make check` locally and everything passes
- [ ] I added or updated tests for the change
- [ ] I updated documentation (README, ARCHITECTURE, docs/) if behavior visible to users changed
- [ ] I updated `CHANGELOG.md` under the `## [Unreleased]` section
- [ ] I signed off my commits (`git commit -s`), certifying the [DCO](https://developercertificate.org/) myself

## AI assistance

- [ ] No AI tool was used
- [ ] An AI tool was used (which one, and for what):

## Review status

An AI review or a green CI is not an independent review.

- [ ] Independently reviewed by a person who did not write it: @
- [ ] **Not independently reviewed**

## Cryptographic / security code

Scope and requirements: [CONTRIBUTING.md](https://github.com/kabNath/vidimus/blob/main/CONTRIBUTING.md#cryptographic-and-security-code).

- [ ] This PR does not change cryptographic or security behaviour
- [ ] This PR does, and it contains nothing unrelated. In that case:
  - [ ] Risk and threat analysis:
  - [ ] Reproducible test vectors for the new code paths
  - [ ] Positive and negative tests, including rejection of altered data
  - [ ] No reference vector changed, or each change is justified here:
  - [ ] The independent verifier passes (`make verifier`)
  - [ ] What this protects against, and what it does not:
  - [ ] 24 hours have passed since the last substantial cryptographic commit, and I re-read the whole diff on (date):

## Additional context

Anything else reviewers should know.
