# Federated evaluation: kit for participants and the coordinator (A8)

This kit lets three or more organisations combine one metric without sharing traces or data. It uses `vidimus.federate`, which refuses an aggregate below three parties and writes its own assumptions into the result. The tool is `scripts/federation_kit.py`.

**What this kit is not.** A run in which one person plays every party is a software test, as in `tests/test_federation_kit.py`. It is never a federated validation. The registry records keys, not who holds them: the coordinator must establish by other means, such as an agreement or an institutional contact, that each key belongs to a separate organisation.

## Roles

| role | holds | never holds |
|---|---|---|
| participant | its own private key, its data, its traces, its judge | another party's key or data |
| coordinator | the frozen registry of public keys, the signed contributions, the result | any private key, any trace |

## Steps

1. **Agree the protocol before any measurement.** Fix:
   - the metric name and its definition;
   - the item population each party samples from;
   - the minimum `n`;
   - the interval method (bootstrap by default in vidimus);
   - whether the parties may be treated as independent.

   Write all of this down and date it.
2. **Each participant creates its own key** on its own machine:
   `python scripts/federation_kit.py keygen --keys-dir ./my-keys --party "<organisation name>"`.
   It sends only `./my-keys/registration.json` to the coordinator. That file holds the public key and its fingerprint.
3. **The coordinator freezes the registry before any contribution arrives:**
   `python scripts/federation_kit.py registry --out registry.json reg-*.json`.
   It sends `registry.json`, and its `registry_digest`, to every participant. The registry refuses:
   - a duplicate party or key;
   - a fingerprint that does not match its key.
4. **Each participant measures on its own data** with vidimus. The result is a `CalibratedMetric`, saved as JSON: point estimate, interval, `n`, method and judges.
5. **Each participant signs its metric:**
   `python scripts/federation_kit.py contribute --metric metric.json --key ./my-keys/<fingerprint>.priv.pem --party "<name>" --judge <judge model> --out contribution.json`.
   It sends `contribution.json`, and nothing else.
6. **The coordinator verifies and combines:**
   `python scripts/federation_kit.py combine --registry registry.json --name <metric> --out result.json contribution-*.json`.
   The combination is refused if:
   - a key is not in the registry;
   - a key signs under another party's name;
   - a signature does not verify, which happens after any change to a metric;
   - fewer than three parties contribute.

   Add `--no-independence` for the worst-case interval under arbitrary correlation.

## What the result says, and what it does not

- **It says:** an n-weighted point estimate and an interval from combined variances, with the independence assumption stated, and how much wider the interval would be under correlation.
- **It also gives:** heterogeneity, which flags parties that measure different things; the diversity of judges and methods (agreement between parties that share a judge is not corroboration); and the digests of the contributions that were combined.
- **It cannot establish** that any party measured honestly, or that the parties are separate organisations. Both statements are written into `result.json`.

## Status (31 Dec 2026)

- **What exists:** software, with tests that include tampering, an unregistered key, a borrowed name, the privacy floor and a forged fingerprint. Each check has a mutant that the tests catch.
- **What has not happened:** no federated run. That needs at least three independent participants, and none has been recruited. Recruiting them is the owner's decision.
