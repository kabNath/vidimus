# Security Policy

Vidimus handles cryptographic primitives (Ed25519 signatures, SHA-256 Merkle trees, canonical JSON). Bugs in these can cause undetectable trust failures. We take reports seriously.

**Vidimus is in alpha, is maintained by one person, and has not had an independent security or cryptographic review.** Get one before any sensitive production use.

## Reporting a vulnerability

**Do not put the details of a vulnerability in a public issue or pull request.**

Report it privately on GitHub: [**Report a vulnerability**](https://github.com/kabNath/vidimus/security/advisories/new) (repository → *Security* → *Advisories*). Please include:

- a description of the vulnerability;
- steps to reproduce;
- your assessment of the impact;
- any suggested mitigation.

If that page is not available to you, open a public issue that says **only** that you have a security report and need a private channel. There is no project email address.

## What to expect

These are the targets of a single maintainer working in the open, not a guaranteed service level:

| Step | Target |
|---|---|
| Acknowledgement | 72 hours |
| Fix, high severity | 14 days |
| Fix, medium severity | 30 days |
| Fix, low severity | 90 days |

If you hear nothing within 7 days, comment on the report, or open a public issue without details.

## Disclosure policy

We follow coordinated disclosure:

1. You report privately.
2. We confirm the issue and develop a fix.
3. We publish the fix and a security advisory, and credit you unless you prefer to remain anonymous.
4. We ask for a 90-day embargo from the date of the report, extendable by agreement if the fix requires complex coordination.

## In scope

- Cryptographic primitives: `vidimus.audit.merkle`, `vidimus.audit.signing`, `vidimus.audit.canonical`, and the use of SHA-256
- Attestations and their verification: `vidimus.audit.attest`
- Key management: `vidimus.audit.keys`
- Run manifests, trust lists, expiry, revocation and time proofs: `vidimus.audit.manifest` and `vidimus.audit.trust`, once released
- The independent verifier: `verifier/`
- The on-chain anchor contract: `contracts/VidimusAnchor.sol`
- Authentication of the services and receivers, where it exists
- Any path that could allow an attacker to:
  - forge a valid attestation without the signing key;
  - cause `verify()` to return `True` on a tampered attestation;
  - cause `verify()` to return `False` on a valid attestation;
  - read private keys from disk despite documented permission requirements;
  - bypass canonical JSON determinism to construct hash collisions;
  - have a run with missing, substituted or added results reported as complete;
  - have an expired, revoked or untrusted key accepted.

## Out of scope

- Issues in dependencies (report those upstream; we will pull in fixes promptly)
- Denial of service through resource exhaustion (the ingestion layer is not hardened for adversarial inputs; this is a known limitation)
- The absence of authentication on `vidimus.receivers.otlp` (known: do not expose it to an untrusted network)
- Issues in example code under `examples/`
- Social engineering attacks against maintainers
- Vulnerabilities requiring physical access to a developer's machine

## Known gaps in verification

The Solidity contract is not compiled, tested or analysed in CI, and nothing here should be read as saying it has been validated. The full list of what CI does not cover is in [CONTRIBUTING.md](CONTRIBUTING.md#what-ci-does-not-cover). How cryptographic changes are handled is in [CONTRIBUTING.md](CONTRIBUTING.md#cryptographic-and-security-code).

## Supported versions

During alpha (0.x), only the latest version receives security fixes.

After 1.0, the latest minor version and the previous minor receive fixes for 6 months.

## Cryptographic review

If you are a cryptographer interested in reviewing the Vidimus attestation protocol, please open an [issue](https://github.com/kabNath/vidimus/issues), without details of any vulnerability. There is currently no budget for paid audits.

## Bug bounty

There is no bug bounty program. Reporters are credited in the advisory and the release notes, with their consent.
