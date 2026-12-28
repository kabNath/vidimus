// Local tests for contracts/VidimusAnchor.sol.
//
// The contract is compiled with solc-js and executed in an in-process EVM (@ethereumjs/evm).
// Nothing here connects to a network, an RPC endpoint or a wallet, and no key is used:
// calls are made with `runCall` from plain addresses, which needs no signature.
//
//   cd contracts && npm ci && npm test
//
// See contracts/TESTING.md.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import solc from "solc";
import { createEVM } from "@ethereumjs/evm";
import { MerkleStateManager } from "@ethereumjs/statemanager";
import { Address, bytesToHex, hexToBytes } from "@ethereumjs/util";
import { keccak_256 } from "@noble/hashes/sha3.js";

const here = dirname(fileURLToPath(import.meta.url));
const SOURCE_NAME = "VidimusAnchor.sol";
const source = readFileSync(join(here, "..", SOURCE_NAME), "utf8");

// ---------------------------------------------------------------- compilation

const compilerInput = {
  language: "Solidity",
  sources: { [SOURCE_NAME]: { content: source } },
  settings: {
    optimizer: { enabled: true, runs: 200 },
    outputSelection: { "*": { "*": ["abi", "evm.bytecode.object", "evm.deployedBytecode.object"] } },
  },
};
const output = JSON.parse(solc.compile(JSON.stringify(compilerInput)));
const diagnostics = output.errors ?? [];
const compiled = output.contracts?.[SOURCE_NAME]?.VidimusAnchor;

// --------------------------------------------------------------------- helpers

const keccak = (s) => keccak_256(new TextEncoder().encode(s));
const hex = (u8) => bytesToHex(u8).slice(2);
const word = (n) => BigInt(n).toString(16).padStart(64, "0");
const bytes32 = (byte) => byte.repeat(32); // e.g. bytes32("ab") -> 0xabab...ab (hex, no 0x)
const selector = (sig) => hex(keccak(sig)).slice(0, 8);
const ANCHORED_TOPIC = hex(keccak("Anchored(address,bytes32,bytes32,uint64)"));

const ALICE = new Address(hexToBytes("0x" + "a1".repeat(20)));
const BOB = new Address(hexToBytes("0x" + "b0".repeat(20)));
// Transaction origin used when the caller is a contract (e.g. a forwarder): the event must name msg.sender.
const RELAYER = new Address(hexToBytes("0x" + "e0".repeat(20)));

function block(timestamp) {
  return {
    header: {
      number: 1n,
      coinbase: new Address(new Uint8Array(20)),
      timestamp: BigInt(timestamp),
      difficulty: 0n,
      prevRandao: new Uint8Array(32),
      gasLimit: 30_000_000n,
      baseFeePerGas: 0n,
      getBlobGasPrice: () => undefined,
    },
  };
}

// ABI-encode anchor(bytes32,bytes32)
const encodeAnchor = (ws, h) => selector("anchor(bytes32,bytes32)") + ws + h;

// ABI-encode anchorBatch(bytes32[],bytes32[])
function encodeBatch(wss, hs) {
  const headA = 64;
  const headB = headA + 32 * (1 + wss.length);
  return (
    selector("anchorBatch(bytes32[],bytes32[])") +
    word(headA) +
    word(headB) +
    word(wss.length) +
    wss.join("") +
    word(hs.length) +
    hs.join("")
  );
}

async function deploy() {
  const evm = await createEVM({ stateManager: new MerkleStateManager() });
  const res = await evm.runCall({ caller: ALICE, data: hexToBytes("0x" + compiled.evm.bytecode.object), gasLimit: 5_000_000n });
  assert.equal(res.execResult.exceptionError, undefined, "deployment must succeed");
  return { evm, address: res.createdAddress };
}

async function call(ctx, { caller = ALICE, origin = caller, data, value = 0n, timestamp = 1_700_000_000 }) {
  const res = await ctx.evm.runCall({
    caller,
    origin,
    to: ctx.address,
    data: hexToBytes("0x" + data),
    value,
    gasLimit: 1_000_000n,
    block: block(timestamp),
    skipBalance: true,
  });
  return res.execResult;
}

// A log is [address, topics[], data].
function decodeLog([addr, topics, data]) {
  const d = hex(data);
  return {
    address: hex(addr),
    topic0: hex(topics[0]),
    issuer: hex(topics[1]).slice(24),
    workspaceId: hex(topics[2]),
    anchorHash: d.slice(0, 64),
    timestamp: BigInt("0x" + d.slice(64, 128)),
    topicCount: topics.length,
    dataLength: data.length,
  };
}

// Opcodes of the runtime code, skipping PUSH immediates and the trailing CBOR metadata.
function opcodes(runtimeHex) {
  const code = hexToBytes("0x" + runtimeHex);
  const metaLen = (code[code.length - 2] << 8) | code[code.length - 1];
  const end = code.length - metaLen - 2;
  const ops = [];
  for (let i = 0; i < end; i++) {
    const op = code[i];
    ops.push(op);
    if (op >= 0x60 && op <= 0x7f) i += op - 0x5f;
  }
  return new Set(ops);
}

// ----------------------------------------------------------------------- tests

test("compiles without errors or warnings", () => {
  const messages = diagnostics.map((d) => `${d.severity}: ${d.formattedMessage}`);
  assert.deepEqual(messages, [], messages.join("\n"));
  assert.ok(compiled, "VidimusAnchor must be in the compiler output");
});

test("ABI matches the subset that the Python SDK uses (src/vidimus/audit/anchor.py)", () => {
  // Copied from VIDIMUS_ANCHOR_ABI; keep the two in step.
  const sdk = [
    {
      anonymous: false,
      inputs: [
        { indexed: true, internalType: "address", name: "issuer", type: "address" },
        { indexed: true, internalType: "bytes32", name: "workspaceId", type: "bytes32" },
        { indexed: false, internalType: "bytes32", name: "anchorHash", type: "bytes32" },
        { indexed: false, internalType: "uint64", name: "timestamp", type: "uint64" },
      ],
      name: "Anchored",
      type: "event",
    },
    {
      inputs: [
        { internalType: "bytes32", name: "workspaceId", type: "bytes32" },
        { internalType: "bytes32", name: "anchorHash", type: "bytes32" },
      ],
      name: "anchor",
      outputs: [],
      stateMutability: "nonpayable",
      type: "function",
    },
  ];
  for (const entry of sdk) {
    const found = compiled.abi.find((e) => e.type === entry.type && e.name === entry.name);
    assert.deepEqual(found, entry);
  }
  const names = compiled.abi.map((e) => `${e.type}:${e.name ?? ""}`).sort();
  assert.deepEqual(names, ["event:Anchored", "function:anchor", "function:anchorBatch"]);
});

test("runtime code has no storage writes, external calls, self-destruct or delegatecall", () => {
  const ops = opcodes(compiled.evm.deployedBytecode.object);
  const forbidden = { 0x55: "SSTORE", 0xf0: "CREATE", 0xf1: "CALL", 0xf2: "CALLCODE", 0xf4: "DELEGATECALL", 0xf5: "CREATE2", 0xfa: "STATICCALL", 0xff: "SELFDESTRUCT" };
  for (const [op, name] of Object.entries(forbidden)) {
    assert.ok(!ops.has(Number(op)), `${name} must not appear in the runtime code`);
  }
  assert.ok(ops.has(0xa3), "LOG3 (the Anchored event) must appear");
});

test("anchor emits exactly one Anchored event with issuer, workspace, hash and block timestamp", async () => {
  const ctx = await deploy();
  const ws = bytes32("11");
  const h = bytes32("22");
  const r = await call(ctx, { data: encodeAnchor(ws, h), timestamp: 1_735_689_600 });
  assert.equal(r.exceptionError, undefined);
  assert.equal(r.logs.length, 1);
  const log = decodeLog(r.logs[0]);
  assert.equal(log.address, hex(ctx.address.bytes));
  assert.equal(log.topicCount, 3);
  assert.equal(log.topic0, ANCHORED_TOPIC);
  assert.equal(log.issuer, hex(ALICE.bytes));
  assert.equal(log.workspaceId, ws);
  assert.equal(log.anchorHash, h);
  assert.equal(log.timestamp, 1_735_689_600n);
  assert.equal(log.dataLength, 64);
  assert.equal(r.returnValue.length, 0);
});

test("anchor writes no state", async () => {
  const ctx = await deploy();
  const before = await ctx.evm.stateManager.dumpStorage(ctx.address);
  await call(ctx, { data: encodeAnchor(bytes32("33"), bytes32("44")) });
  const after = await ctx.evm.stateManager.dumpStorage(ctx.address);
  assert.deepEqual(before, {});
  assert.deepEqual(after, {});
});

test("duplicate anchors are accepted and each emits its own event (no deduplication by design)", async () => {
  const ctx = await deploy();
  const data = encodeAnchor(bytes32("55"), bytes32("66"));
  const first = await call(ctx, { data, timestamp: 1000 });
  const second = await call(ctx, { data, timestamp: 2000 });
  assert.equal(first.exceptionError, undefined);
  assert.equal(second.exceptionError, undefined);
  assert.equal(decodeLog(first.logs[0]).timestamp, 1000n);
  assert.equal(decodeLog(second.logs[0]).timestamp, 2000n);
});

test("there is no access control: any caller can anchor, and the event records that caller", async () => {
  const ctx = await deploy();
  const ws = bytes32("77");
  const h = bytes32("88");
  // Bob anchors the same (workspace, hash) that Alice would: the event names Bob, not Alice.
  const r = await call(ctx, { caller: BOB, data: encodeAnchor(ws, h) });
  assert.equal(r.exceptionError, undefined);
  assert.equal(decodeLog(r.logs[0]).issuer, hex(BOB.bytes));
});

test("the issuer is msg.sender, not tx.origin, for both anchor and anchorBatch", async () => {
  const ctx = await deploy();
  const single = await call(ctx, { caller: BOB, origin: RELAYER, data: encodeAnchor(bytes32("01"), bytes32("02")) });
  assert.equal(decodeLog(single.logs[0]).issuer, hex(BOB.bytes));
  const batch = await call(ctx, { caller: BOB, origin: RELAYER, data: encodeBatch([bytes32("01")], [bytes32("02")]) });
  assert.equal(decodeLog(batch.logs[0]).issuer, hex(BOB.bytes));
});

test("zero values are accepted as they are", async () => {
  const ctx = await deploy();
  const r = await call(ctx, { data: encodeAnchor(word(0), word(0)), timestamp: 0 });
  assert.equal(r.exceptionError, undefined);
  const log = decodeLog(r.logs[0]);
  assert.equal(log.workspaceId, word(0));
  assert.equal(log.anchorHash, word(0));
  assert.equal(log.timestamp, 0n);
});

test("the largest uint64 timestamp is kept; larger block timestamps are truncated modulo 2^64", async () => {
  const ctx = await deploy();
  const max = (1n << 64n) - 1n;
  const r1 = await call(ctx, { data: encodeAnchor(bytes32("01"), bytes32("02")), timestamp: max });
  assert.equal(decodeLog(r1.logs[0]).timestamp, max);
  // Documents the uint64 cast; irrelevant in practice (2^64 seconds is ~5.8e11 years).
  const r2 = await call(ctx, { data: encodeAnchor(bytes32("01"), bytes32("02")), timestamp: max + 6n });
  assert.equal(decodeLog(r2.logs[0]).timestamp, 5n);
});

test("sending value reverts (functions are non-payable, there is no receive or fallback)", async () => {
  const ctx = await deploy();
  const r = await call(ctx, { data: encodeAnchor(bytes32("01"), bytes32("02")), value: 1n });
  assert.ok(r.exceptionError, "a call with value must revert");
  assert.equal(r.logs?.length ?? 0, 0);
  const plain = await call(ctx, { data: "", value: 1n });
  assert.ok(plain.exceptionError, "a plain transfer must revert");
});

test("empty calldata, an unknown selector and truncated arguments revert without an event", async () => {
  const ctx = await deploy();
  for (const data of ["", "deadbeef", encodeAnchor(bytes32("01"), bytes32("02")).slice(0, 8 + 64 + 10)]) {
    const r = await call(ctx, { data });
    assert.ok(r.exceptionError, `calldata ${data.slice(0, 16)}... must revert`);
    assert.equal(r.logs?.length ?? 0, 0);
  }
});

test("anchorBatch emits one event per pair, in order, with one shared timestamp", async () => {
  const ctx = await deploy();
  const wss = [bytes32("a1"), bytes32("a2"), bytes32("a3")];
  const hs = [bytes32("b1"), bytes32("b2"), bytes32("b3")];
  const r = await call(ctx, { caller: BOB, data: encodeBatch(wss, hs), timestamp: 4242 });
  assert.equal(r.exceptionError, undefined);
  assert.equal(r.logs.length, 3);
  r.logs.map(decodeLog).forEach((log, i) => {
    assert.equal(log.topic0, ANCHORED_TOPIC);
    assert.equal(log.issuer, hex(BOB.bytes));
    assert.equal(log.workspaceId, wss[i]);
    assert.equal(log.anchorHash, hs[i]);
    assert.equal(log.timestamp, 4242n);
  });
});

test("anchorBatch with empty arrays succeeds and emits nothing", async () => {
  const ctx = await deploy();
  const r = await call(ctx, { data: encodeBatch([], []) });
  assert.equal(r.exceptionError, undefined);
  assert.equal(r.logs?.length ?? 0, 0);
});

test("anchorBatch with arrays of different lengths reverts with the documented reason", async () => {
  const ctx = await deploy();
  const r = await call(ctx, { data: encodeBatch([bytes32("01"), bytes32("02")], [bytes32("03")]) });
  assert.ok(r.exceptionError, "length mismatch must revert");
  assert.equal(r.logs?.length ?? 0, 0);
  // Error(string) revert data: selector 08c379a0, offset, length, utf-8 text.
  const ret = hex(r.returnValue);
  assert.equal(ret.slice(0, 8), selector("Error(string)"));
  const len = Number(BigInt("0x" + ret.slice(8 + 64, 8 + 128)));
  const text = Buffer.from(ret.slice(8 + 128, 8 + 128 + 2 * len), "hex").toString("utf8");
  assert.equal(text, "VidimusAnchor: length mismatch");
});

test("gas: a single anchor stays within the documented order of magnitude (~25,000 per transaction)", async () => {
  const ctx = await deploy();
  const data = encodeAnchor(bytes32("ab"), bytes32("cd"));
  const r = await call(ctx, { data });
  // Intrinsic cost of a transaction: 21,000 + 16 per non-zero calldata byte + 4 per zero byte.
  const bytes = hexToBytes("0x" + data);
  const intrinsic = 21_000n + bytes.reduce((s, b) => s + (b === 0 ? 4n : 16n), 0n);
  const total = intrinsic + r.executionGasUsed;
  assert.ok(total < 30_000n, `total gas ${total} should stay below 30,000`);
  console.log(`anchor(): execution ${r.executionGasUsed} gas, transaction total ${total} gas`);
});
