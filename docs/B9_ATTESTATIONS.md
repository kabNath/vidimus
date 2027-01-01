# B9: the attestations of the Project 1 research records

Split out of `docs/RELEASE_PREPARATION.md` so that the cryptographic change (key handling and the retrospective attestation)
can be reviewed in a pull request of its own, as `CONTRIBUTING.md` requires. Nothing here has been signed: the retrospective
statement waits for the maintainer's key decision (`docs/B9_SIGNING_KEY_DECISION.md`).

No model was trained for this document. Paths are relative to the experiment working directory (`$AIB_WORK`); the outputs of
this preparation are in `release-prep-20261224/`.

| check | tool | result |
|---|---|---|
| Historical signed records | `research/tracking/reattest.py` | **6 of 6 intact** (hash and signature). Identity and time are not established (§1) |

## 1. What the records establish, and the fix

### 1.1 What the historical records establish, property by property

| record | integrity | key listed in `trusted-keys.json` | listed before it signed | time |
|---|---|---|---|---|
| pretraining (`runs/…/record.signed.json`) | intact | no | – | declared only |
| post-training (`posttrain.record.signed.json`) | intact | no | – | declared only |
| adaptation B3–B5 (`adaptation.record.signed.json`) | intact | yes | **no, 0 s** | declared only |
| B4 baseline recomputation (`b4_baseline.json`) | intact | yes | **no, 0 s** | declared only |
| B7 (`interp.record.signed.json`) | intact | yes | **no, 0 s** | declared only |
| B8 (`inference.record.signed.json`) | intact | yes | **no, 0 s** | declared only |

Two signing formats coexist. `research/adapt/pipeline.py:sign_payload` hashed the body **before** adding `key_id`. So in the last
four records `key_id` is outside what was signed. It is still consistent: it is the fingerprint of the embedded public key. A
verifier that includes `key_id` reports these four records as altered. They are not. `reattest.py` recognises both formats and
names the one it found.

### 1.2 The defect behind "listed before it signed: no"

`ensure_signing_key()` looked for a file named `project1-signing.pem`. Nothing ever wrote that name: `save_keypair` names keys by
fingerprint. So **each `attest` or `rebaseline` call created a new key** and listed it in the same second. Five keys came out of
this. Three records (adaptation, B7, B8) say "the signing key was registered before this record". The registration preceded them by zero seconds, and the
same process wrote both. So that sentence was not true.

A fifth listed key (`47c1fa5f…`, listed 22 Dec 06:46:53 UTC) signs no record that survives. Its origin is not established.

The pretraining and post-training stages fell back to keys generated in the process, which are not listed anywhere.

The library's own trust layer (`vidimus.audit.trust.load_trusted_keys`) **rejects** the list as it stands: it admits at most one current key, and all five are current. `reattest.py sign` runs the same check. The options for the owner are in `docs/B9_SIGNING_KEY_DECISION.md`.

**Corrected on this branch:**

- `ensure_signing_key()` loads only the key named by `AIB_SIGNING_KEY_FILE`, and only if `trusted-keys.json` already lists it. It
  never creates one. `write_trusted_keys()` is no longer called by any stage.
- Pretraining, post-training, adaptation, B7 and B8 all use it, and each checks the key **before** the work starts (B7 and B8: whenever the run includes their `attest` stage), not after hours of
  GPU time.
- The false sentence is removed from the records' `attests`. Each record now carries the key's listing date as the operator's own date,
  not as a proof.
- A test fails if any research stage outside the verifier calls `generate_keypair(`.

**Do not run the `attest` or `rebaseline` commands of an older commit:** they would create a key.

### 1.3 The retrospective statement

`research/tracking/reattest.py` has three separate steps:

- `prepare` writes an **unsigned** statement. It hashes 39 files of B2–B8 and the export, records which historical record (if any)
  covers each file, and records integrity, identity and time separately for each historical record.
- `sign` needs an existing key that is already listed. It never creates one. **It has not been run.**
- `verify` re-hashes the files, then answers the three questions separately.

Prepared: `release-prep-20261224/b9/retrospective-statement.unsigned.json` (sha256 `d4fd9719…`), from
`release-prep-20261224/b9/reattest-plan.json`. The historical records are unchanged.

What the statement shows about coverage:

- The six B4 weight files, `b5.json`, `b6.json` and the export are **covered by no historical record**. The adaptation
  record signs the digests of an intermediate four-variant `b4.json` and of an older `b5.json`. The final `b4.json` **is**
  covered: the signed `b4_baseline.json` names its SHA-256 (`12e8aa81…`), as the statement shows. *Corrected 28 Dec 2026: this
  line used to say that the final `b4.json` was covered by no record.*
- **B6 was never attested.**
- No receipt of B3–B8 records the code commit. A local patch to `research/adapt/lora.py` existed during that period, so the code
  state of B4 is not established.
- No date is vouched for by anyone other than the signer.

Signing the statement does not repair any of these gaps after the fact. It adds one dated claim by an identified key: "these files, by
these hashes, are the ones I hold for these experiments". Its value depends on a key that was listed earlier and is kept apart from
the machine that runs the experiments. A time proof, if one is wanted, has to come from outside: an RFC 3161 timestamp authority,
OpenTimestamps, or a public commit of the hash. Each of these sends only a hash, and each needs the owner's approval.

## 2. Why B9 stays open

| item | criterion, unchanged | met? |
|---|---|---|
| B9 | every Axis-B run attested (configuration, dataset hash, checkpoint hash, results) and verifiable | **no**: integrity holds for six records; identity and time for none; B6 and the B4 weights have no record |
