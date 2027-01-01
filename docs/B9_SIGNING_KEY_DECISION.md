# B9: decision on the signing key

**For the owner to decide.** Nothing in this document has been done. No key was created, read or used to prepare it.

## Where things stand

- Five keys are listed in the experiment folder's `trusted-keys.json`. **Each was created by the run that first signed with it, and
  listed in the same second** (`docs/B9_ATTESTATIONS.md` §1.2). Their private halves are on the GPU machine, in the folder where
  the runs created them. Nothing ties any of them to a person.
- One of them, `47c1fa5f…` (listed 22 Dec 06:46:53 UTC), signs no record that survives. Its origin is not established.
- The pretraining and post-training records were signed by keys that are listed nowhere.
- **The library's own trust layer rejects this list.** `vidimus.audit.trust.load_trusted_keys` admits at most one current key, and
  all five are current. `reattest.py sign` now runs that same check, so it refuses to sign until the list is corrected.
- The six historical records are intact. A retrospective statement over 39 files is prepared **unsigned**
  (`release-prep-20261224/b9/retrospective-statement.unsigned.json`).
- **B9 stays open.** Its criterion is that every Axis-B run is attested (configuration, dataset hash, checkpoint hash, results) and
  verifiable. Today, integrity is established for six records. Identity and time are established for none. B6 has no record, and
  the B4 weights are covered by no record.

## Decision 1: which key signs the retrospective statement

| option | what it gives | what it does not give | recommendation |
|---|---|---|---|
| **A. A new key, created by the owner, listed and published before it signs** | the only option where the listing comes before the signature. If the fingerprint is committed to the public repository first, the Git history and GitHub give an outside, though not cryptographic, record of when it was listed | proof of who holds the key beyond the owner's word; protection if the key leaks | **recommended** |
| B. Reuse one of the five existing keys | no new key | any earlier commitment: each was listed when it first signed. Its private half was created by an experiment process, on the experiment machine | not recommended |
| C. Sign nothing | the statement stays a list of hashes, identified by its own hash | any identity | acceptable if B9's identity property is given up for this release |

How to carry out option A. These are the owner's steps; none of them has been run.

1. On a machine of your choice, **preferably not the GPU machine**, run `vidimus keys generate`. It writes the private key with
   mode 0600 and prints the fingerprint. Never commit the private key or send it anywhere.
2. Put the trusted-key list in the format of `vidimus.audit.trust`:
   - one current key: the new one, with `valid_from` set to the day you list it;
   - each of the five old keys with a `valid_until`, the last day it signed. Or mark it `revoked_at` with a `revocation_reason`
     if you consider it untrustworthy. `47c1fa5f…` is the obvious candidate for revocation, reason "origin unknown".
3. Commit and push the updated list, or only the new fingerprint, **before** signing.
4. Then sign:
   `AIB_SIGNING_KEY_FILE=<key> python -m research.tracking.reattest sign --statement <unsigned> --key-file <key> --trusted-keys <list> --out <signed>`.
   Then check it with `verify`.

The same key, named through `AIB_SIGNING_KEY_FILE`, is what every research stage now requires before it starts.

## Decision 2: a proof of time (optional)

Today every date in the records is declared by the signer. To have a date vouched for by somebody else, the content hash of the
signed statement can be sent to one of the following. **Each sends only a hash, never a file. Each needs your approval, because it
sends data out.**

| service | what proves the date | cost | in this code today |
|---|---|---|---|
| RFC 3161 timestamp authority | a token signed by the authority | free authorities exist | `TimeProof` fields exist. No `TimestampVerifier` is shipped, so a token would be stored but not verified by Vidimus |
| OpenTimestamps | anchoring in the Bitcoin blockchain, final after a few hours | free | same |
| Public Git commit of the hash | the commit time on GitHub | free | the date is vouched for by GitHub, not by a cryptographic proof |

Without one of these, the statement keeps saying, correctly, "declared only".

## Decision 3: what to do with the old records

**Recommendation: keep them as they are.** They are intact, and the retrospective statement describes each one with its file hash
and its limits.

They contain one untrue sentence: "the signing key was registered before this record", in three of them. Editing them would break
their signatures. The correction is recorded in the statement and in `docs/B9_ATTESTATIONS.md`; the records themselves stay
untouched.
