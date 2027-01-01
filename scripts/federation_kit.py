"""A8 participant kit: signed contributions and their combination, for at least three independent parties.

Every party keeps its own key. The coordinator never holds a participant's private key, and never sees a trace.

    # 1. each participant, once, on its own machine
    python scripts/federation_kit.py keygen --keys-dir ./my-keys --party "Org A"
    #    -> sends ./my-keys/registration.json (public key and fingerprint only) to the coordinator, BEFORE any measurement

    # 2. the coordinator freezes the registry before any contribution arrives
    python scripts/federation_kit.py registry --out registry.json reg-a.json reg-b.json reg-c.json

    # 3. each participant measures on its own data, then signs its metric
    python scripts/federation_kit.py contribute --metric metric.json --key ./my-keys/<fingerprint>.priv.pem \
        --party "Org A" --judge <judge model id> --out contribution-a.json

    # 4. the coordinator verifies and combines
    python scripts/federation_kit.py combine --registry registry.json --name accuracy --out result.json \
        contribution-a.json contribution-b.json contribution-c.json

What the result can and cannot say is written into it (`vidimus.federate.aggregate`). A run of this kit with parties simulated by
one person is a software test, never a federated validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from vidimus.audit.canonical import canonicalize
from vidimus.audit.keys import generate_keypair, load_keypair, public_key_from_hex, save_keypair
from vidimus.audit.schemas import CalibratedMetric
from vidimus.audit.signing import sign_hex, verify_hex
from vidimus.federate import Contribution, aggregate

KIT_VERSION = "federation-kit-1"


def _digest(obj: Any) -> str:
    return hashlib.sha256(canonicalize(obj)).hexdigest()


def keygen(keys_dir: Path, party: str) -> dict:
    kp = generate_keypair()
    save_keypair(kp, keys_dir)
    reg = {"kit": KIT_VERSION, "party": party, "public_key_hex": kp.public_key_hex, "fingerprint": kp.fingerprint}
    (keys_dir / "registration.json").write_text(json.dumps(reg, indent=2) + "\n")
    return reg


def registry(registrations: list[dict]) -> dict:
    parties, fps = [r["party"] for r in registrations], [r["fingerprint"] for r in registrations]
    if len(set(parties)) != len(parties) or len(set(fps)) != len(fps):
        raise ValueError("a party or a key is registered twice")
    for r in registrations:
        public_key_from_hex(r["public_key_hex"])  # refuses a malformed key
        # The fingerprint vidimus uses: SHA-256 of the 32-byte raw public key (vidimus.audit.keys).
        if hashlib.sha256(bytes.fromhex(r["public_key_hex"])).hexdigest() != r["fingerprint"]:
            raise ValueError(f"{r['party']}: the fingerprint does not match the public key")
    body = {"kit": KIT_VERSION, "parties": sorted(registrations, key=lambda r: r["party"])}
    return {**body, "registry_digest": _digest(body)}


def contribute(metric: dict, key_path: Path, party: str, judges: list[str], method: str) -> dict:
    m = CalibratedMetric.model_validate(metric)  # refuses a metric without n or interval
    kp = load_keypair(key_path)
    body = {"kit": KIT_VERSION, "party": party, "fingerprint": kp.fingerprint, "metric": m.model_dump(mode="json"),
            "judges": sorted(judges), "method": method}
    return {**body, "signature": sign_hex(kp.private_key, canonicalize(body))}


def verify_contribution(c: dict, reg: dict) -> list[str]:
    """Problems with one contribution against the frozen registry; empty when it verifies."""
    entry = next((p for p in reg["parties"] if p["fingerprint"] == c.get("fingerprint")), None)
    if entry is None:
        return [f"{c.get('party')!r}: key {c.get('fingerprint')} is not in the registry"]
    problems = []
    if entry["party"] != c.get("party"):
        problems.append(f"key {entry['fingerprint']} is registered to {entry['party']!r}, not {c.get('party')!r}")
    body = {k: v for k, v in c.items() if k != "signature"}
    if not verify_hex(public_key_from_hex(entry["public_key_hex"]), c.get("signature", ""), canonicalize(body)):
        problems.append(f"{c.get('party')!r}: the signature does not verify")
    return problems


def combine(name: str, contributions: list[dict], reg: dict, *, assume_independent: bool = True) -> dict:
    problems = [p for c in contributions for p in verify_contribution(c, reg)]
    if problems:
        raise ValueError("; ".join(problems))
    parsed = [Contribution(party=c["party"], metric=CalibratedMetric.model_validate(c["metric"]), key_id=c["fingerprint"],
                           judges=tuple(c["judges"]), method=c["method"]) for c in contributions]
    result = aggregate(name, parsed, assume_independent=assume_independent).to_dict()
    return {"kit": KIT_VERSION, "registry_digest": reg["registry_digest"],
            "contributions": {c["party"]: _digest(c) for c in contributions}, "result": result,
            "not_established": ["that any party measured honestly",
                                "that the parties are independent organisations: the registry records keys, not who holds them"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keygen")
    k.add_argument("--keys-dir", type=Path, required=True)
    k.add_argument("--party", required=True)
    r = sub.add_parser("registry")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("registrations", nargs="+", type=Path)
    c = sub.add_parser("contribute")
    c.add_argument("--metric", type=Path, required=True)
    c.add_argument("--key", type=Path, required=True)
    c.add_argument("--party", required=True)
    c.add_argument("--judge", action="append", default=[])
    c.add_argument("--method", default="llm_judge", choices=["llm_judge", "heuristic", "human"])
    c.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("combine")
    m.add_argument("--registry", type=Path, required=True)
    m.add_argument("--name", required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--no-independence", action="store_true")
    m.add_argument("contributions", nargs="+", type=Path)
    a = ap.parse_args(argv)
    out = getattr(a, "out", None)
    if out is not None and out.exists():
        print(f"{out} exists; nothing is overwritten", file=sys.stderr)
        return 2
    try:
        if a.cmd == "keygen":
            print(json.dumps(keygen(a.keys_dir, a.party), indent=2))
            return 0
        if a.cmd == "registry":
            doc = registry([json.loads(p.read_text()) for p in a.registrations])
        elif a.cmd == "contribute":
            doc = contribute(json.loads(a.metric.read_text()), a.key, a.party, a.judge, a.method)
        else:
            doc = combine(a.name, [json.loads(p.read_text()) for p in a.contributions], json.loads(a.registry.read_text()),
                          assume_independent=not a.no_independence)
    except ValueError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
