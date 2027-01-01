"""Retrospective attestation: a statement about finished runs, prepared unsigned, signed only by a named, registered key.

    python -m research.tracking.reattest prepare --plan plan.json --root <work dir> --trusted-keys <file> --out statement.json
    python -m research.tracking.reattest sign    --statement statement.json --key-file <pem> --trusted-keys <file> --out signed.json
    python -m research.tracking.reattest verify  --signed signed.json --root <work dir> --trusted-keys <file>

Three questions, never merged into one answer:

  integrity  are the bytes the ones that were signed, and do the files still have the recorded hashes?
  identity   is the signing key listed, and was it listed BEFORE the document it signed?
  time       does somebody other than the signer vouch for the date?

Rules: no key is ever created here; no existing file is ever overwritten; a historical record is described, never replaced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from research.posttrain.verify import file_sha256, verify_record_integrity
from vidimus.audit.trust import parse_time

SCHEMA = "vidimus.retrospective-attestation.v1"
DOES_NOT_ATTEST = [
    "that the listed files are the ones the original runs wrote at the time: they were hashed when this statement was prepared",
    "when any run took place: every date is declared by the operator, and no third party vouches for one",
    "that a model is useful, or that a negative result has been overcome",
    "that a historical record was right: a record listed here keeps its own scope and its own gaps",
    "who holds the signing key, beyond its entry in the trusted list",
]


def write_new(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as fh:       # "x": an existing file is an error, not a target
        json.dump(obj, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def read_keys(path: Path) -> list[dict]:
    doc = json.loads(Path(path).read_text())
    return doc if isinstance(doc, list) else doc.get("keys", [])


def identity(record: dict, keys: list[dict]) -> dict:
    """Listed is not enough. A key listed in the very second it signs is a key nobody could have known beforehand."""
    entry = next((k for k in keys if k.get("key_id") == record.get("key_id")
                  and k.get("public_key") == record.get("public_key")), None)
    if entry is None:
        return {"listed": False, "listed_before_signing": False,
                "reading": "the key is not in the trusted list: nothing says whose it is"}
    lead = None
    if entry.get("registered_utc") and record.get("issued_at"):
        lead = (parse_time(record["issued_at"]) - parse_time(entry["registered_utc"])).total_seconds()
    before = lead is not None and lead > 0
    return {"listed": True, "registered_utc": entry.get("registered_utc"), "lead_seconds": lead,
            "listed_before_signing": before,
            "reading": ("the key was listed before it signed, by the operator's own dates" if before else
                        "the key was listed at the moment it signed, or later: the list adds no earlier commitment")}


def time_evidence(record: dict) -> dict:
    return {"declared": record.get("issued_at"), "independent_proof": None,
            "reading": "declared by the signer; no timestamp authority, log or ledger vouches for it"}


def integrity(record: dict) -> dict:
    """Two formats were signed. `posttrain` and `pretrain` hash every field but the hash, signature and public key.
    `adapt.sign_payload` (B3-B8 and the baseline recomputation) hashed the body before adding `key_id`, so there `key_id`
    is outside what was signed. A record that passes only the second way is intact, and says so."""
    i = verify_record_integrity(record)
    if i["integrity_ok"] or "key_id" not in record:
        return {"ok": i["integrity_ok"], "format": "all fields signed", "problems": i["problems"]}
    j = verify_record_integrity({k: v for k, v in record.items() if k != "key_id"})
    if j["integrity_ok"]:
        consistent = hashlib.sha256(bytes.fromhex(record["public_key"])).hexdigest() == record["key_id"]
        return {"ok": consistent, "format": "key_id added after signing (adapt.sign_payload)",
                "key_id_matches_embedded_key": consistent, "problems": [] if consistent else
                ["key_id is not the fingerprint of the embedded public key"]}
    return {"ok": False, "format": "neither", "problems": i["problems"]}


def examine(record: dict, keys: list[dict]) -> dict:
    return {"integrity": integrity(record),
            "identity": identity(record, keys), "time": time_evidence(record)}


def _digests_in(obj) -> set[str]:
    if isinstance(obj, dict):
        return set().union(*map(_digests_in, obj.values())) if obj else set()
    if isinstance(obj, list):
        return set().union(*map(_digests_in, obj)) if obj else set()
    return {obj} if isinstance(obj, str) and len(obj) == 64 and all(c in "0123456789abcdef" for c in obj) else set()


def prepare(plan: dict, root: Path, keys: list[dict]) -> dict:
    """`plan` names the files; every hash, every check and every date in the result is computed here."""
    named: dict[str, set[str]] = {}
    records = []
    for rel in plan["historical_records"]:
        rec = json.loads((root / rel).read_text())
        named[rel] = _digests_in({k: v for k, v in rec.items() if k not in ("content_hash", "public_key", "key_id")})
        records.append({"file": rel, "sha256": file_sha256(root / rel), "schema": rec.get("schema"),
                        "key_id": rec.get("key_id"), **examine(rec, keys)})
    experiments = {}
    for name, exp in plan["experiments"].items():
        files = []
        for rel in exp["files"]:
            digest = file_sha256(root / rel)
            files.append({"file": rel, "sha256": digest, "bytes": (root / rel).stat().st_size,
                          "covered_by_historical_record": sorted(r for r, d in named.items() if digest in d)})
        experiments[name] = {**{k: v for k, v in exp.items() if k != "files"}, "files": files}
    return {
        "schema": SCHEMA, "kind": "retrospective: written after the runs, from the files as they are now",
        "prepared_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "experiments": experiments, "historical_records": records, "known_gaps": plan.get("known_gaps", []),
        "attests": ["the signer states that these files, by hash, are the ones it holds for these experiments",
                    "the historical records were checked as described, and are kept unchanged"],
        "does_not_attest": DOES_NOT_ATTEST,
    }


def load_signer(key_file: Path, trusted_keys: Path):
    """The key named by the operator, provided it is already listed. Never a new one, never a guess."""
    from vidimus.audit.keys import load_keypair
    if not Path(key_file).is_file():
        raise SystemExit(f"no key at {key_file}. This tool never creates one.")
    from vidimus.audit.trust import TrustedKeysError, load_trusted_keys
    try:
        parsed = load_trusted_keys(read_keys(trusted_keys))
    except TrustedKeysError as e:
        raise SystemExit(f"{trusted_keys} is not a valid trusted-key list for vidimus.audit.trust: {e}") from None
    kp = load_keypair(Path(key_file))
    entry = next((k for k in parsed if k.key_id == kp.fingerprint), None)
    if entry is None:
        raise SystemExit(f"key {kp.fingerprint} is not in {trusted_keys}. List it first: a key listed while it signs proves nothing.")
    if entry.revoked_at is not None or entry.valid_until is not None:
        raise SystemExit(f"key {kp.fingerprint} is not the current key of {trusted_keys}")
    return kp


def sign(statement: dict, kp) -> dict:
    from vidimus.audit.canonical import canonicalize
    from vidimus.audit.signing import sign_hex
    if statement.get("schema") != SCHEMA:
        raise SystemExit(f"not a {SCHEMA} statement")
    if "signature" in statement:
        raise SystemExit("this statement is already signed")
    body = {**statement, "key_id": kp.fingerprint, "issued_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    digest = hashlib.sha256(canonicalize(body)).hexdigest()
    return {**body, "content_hash": digest, "signature": sign_hex(kp.private_key, digest.encode()), "public_key": kp.public_key_hex}


def verify(signed: dict, root: Path, keys: list[dict]) -> dict:
    changed = []
    listed = [f for e in signed["experiments"].values() for f in e["files"]] + signed["historical_records"]
    for f in listed:
        p = root / f["file"]
        if not p.is_file() or file_sha256(p) != f["sha256"]:
            changed.append(f["file"])
    out = examine(signed, keys)
    out["integrity"]["files_missing_or_changed"] = changed
    out["integrity"]["ok"] = out["integrity"]["ok"] and not changed
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, need in (("prepare", ("plan", "root", "trusted-keys", "out")),
                       ("sign", ("statement", "key-file", "trusted-keys", "out")),
                       ("verify", ("signed", "root", "trusted-keys"))):
        p = sub.add_parser(name)
        for n in need:
            p.add_argument(f"--{n}", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "prepare":
        write_new(a.out, prepare(json.loads(a.plan.read_text()), a.root, read_keys(a.trusted_keys)))
        print(f"prepared, unsigned: {a.out}")
        return 0
    if a.cmd == "sign":
        write_new(a.out, sign(json.loads(a.statement.read_text()), load_signer(a.key_file, a.trusted_keys)))
        print(f"signed: {a.out}")
        return 0
    r = verify(json.loads(a.signed.read_text()), a.root, read_keys(a.trusted_keys))
    print(json.dumps(r, indent=2))
    return 0 if r["integrity"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
