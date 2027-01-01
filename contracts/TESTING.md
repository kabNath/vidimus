# Testing VidimusAnchor.sol locally

`contracts/test/anchor.test.mjs` compiles `VidimusAnchor.sol` with solc-js and runs it in an
in-process EVM (`@ethereumjs/evm`). It needs Node.js 22 or later and the packages pinned in
`contracts/package.json` / `package-lock.json`.

```bash
cd contracts
npm ci        # the only network access: downloading the pinned npm packages
npm test      # node --test test/*.test.mjs
```

## What the tests do not do

- They do not deploy anything to a chain and do not open any RPC connection.
- They use no wallet and no private key. Calls are made with `evm.runCall` from fixed
  addresses; `runCall` does not need a signed transaction.
- They are **not run in CI** today. A passing run is a local result.
- They are not an audit and do not replace a review of the contract by a third party.

## What they check

| Area | Check |
|---|---|
| Compilation | solc 0.8.39 (optimizer on, 200 runs) reports no error and no warning |
| ABI | `Anchored` and `anchor` are identical to `VIDIMUS_ANCHOR_ABI` in `src/vidimus/audit/anchor.py`; the contract exposes nothing else than these and `anchorBatch` |
| Bytecode | the runtime code contains no `SSTORE`, `CALL`, `CALLCODE`, `DELEGATECALL`, `STATICCALL`, `CREATE`, `CREATE2` or `SELFDESTRUCT`, and contains `LOG3` |
| `anchor` | one event, three topics (signature, issuer, workspace id), data = anchor hash and the block timestamp; no storage written |
| Duplicates | anchoring the same pair twice succeeds twice, with two events (no deduplication, by design) |
| Access control | none, by design: any caller can anchor and the event records `msg.sender` (not `tx.origin`) |
| Edge cases | zero values; the largest `uint64` timestamp; truncation modulo 2^64 of larger block timestamps; value sent (reverts); empty calldata, unknown selector, truncated arguments (revert, no event) |
| `anchorBatch` | one event per pair, in order, same timestamp; empty arrays emit nothing; different lengths revert with `VidimusAnchor: length mismatch` |
| Gas | one `anchor` transaction stays below 30,000 gas (measured: 2,342 execution, about 24,400 with the intrinsic cost) |

## Consequences for verifiers

Because there is no access control and no deduplication, an `Anchored` event proves only that
*some address* published a given `(workspaceId, anchorHash)` at a given block time. A verifier
that cares about who anchored must compare the event's `issuer` with an address it trusts.
`OnchainAnchorer.verify_anchor` returns the first matching event whatever its issuer; the
`vidimus verify --check-anchor` command then compares its block, transaction and chain with
those claimed in the attestation.

## Dependency note

Every published `solc` npm release depends on a `tmp` version with known advisories (used
only by solc-js's SMT solver helper, which these tests do not call). `package.json` overrides
`tmp` to 0.2.7, for which `npm audit` reports no vulnerability.
