# Browser verifier

`index.html` is a single static page (no backend, no CDN, no network: its CSP forbids connections). Open it
locally (`file://`), via `http://localhost`, or over HTTPS (WebCrypto needs a secure context), load an
attestation, optionally paste the issuer fingerprint you trust, and press **Verify**.

It recomputes the canonical payload (same rules as `vidimus.audit.canonical`), verifies the Ed25519 signature
(WebCrypto, or an embedded BigInt implementation when the browser lacks Ed25519), the key/fingerprint match,
metric intervals, and the pinned issuer. It shows each check as **passed / failed / warning / not checked**.

**Not checked here, and shown as such:** the Merkle root against the traces (use `vidimus verify --traces`) and
the on-chain anchor (use `vidimus verify --check-anchor`). Without a pinned key the page says the signature
proves integrity, not identity.

**Run manifests.** The page also accepts `{"expected": …, "completion": …}`, the two signed manifests of a run
(`vidimus.audit.manifest`). It is a second implementation of `reconcile()`: signatures, binding, order of the declared
dates, counters, omissions, additions, duplicates and order. The page does not receive the verdicts, so it reports the item
texts, the abstentions and the Merkle root as **not checked**, and never says that a run is complete. It does not evaluate
key expiry, revocation or time proofs: use the library for those. A failed run is shown as failed even when its evidence
is intact. Key pinning works the same way.

`examples/` — `valid.json`, `tampered.json` (headline number edited after signing: signature fails),
`wrong-key.json` (valid signature by another key: passes unpinned, rejected when you pin `trusted-keys.txt`).
The keys are public demo keys derived from seed strings; regenerate with `python verifier/make_examples.py`.

Tests: `node verifier/test.mjs` (and `pytest tests/test_browser_verifier.py`, which also checks the page's
canonical form against Python on random values).

`examples/manifests.json` holds the test vectors for run manifests, read by both `node verifier/test.mjs` and
`tests/test_manifest_vectors.py`; the expected outcomes are written by hand in `verifier/make_manifest_examples.py`. The
same test compares the two implementations on 400 random runs.
