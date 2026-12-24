"""Regenerate verifier/examples/manifests.json (from the repo root: python verifier/make_manifest_examples.py).

Test vectors for run manifests, shared by the Python library (tests/test_manifest_vectors.py) and the independent
verifier (verifier/test.mjs). The outcomes are WRITTEN HERE, not taken from either implementation. The output is
deterministic: demo keys from public seed strings, fixed dates. Never use these keys for anything real.
"""

from __future__ import annotations

import json
from pathlib import Path

from make_examples import demo_key
from vidimus.audit.manifest import (
    CompletionManifest,
    build_expected,
    manifest_sha256,
    sha256_hex,
    sign_manifest,
)
from vidimus.audit.merkle import MerkleTree

OUT = Path(__file__).resolve().parent / "examples" / "manifests.json"
SIGNER, OTHER = demo_key("vidimus-demo-issuer"), demo_key("vidimus-demo-other-issuer")
IDS = ["R01", "R02", "R03", "Ré-04"]  # one id outside ASCII, on purpose
TEXTS = {i: sha256_hex(f"The node shall perform action {i}.") for i in IDS}
BEFORE, STARTED = "2026-01-05T09:00:00Z", "2026-01-05T09:00:05.250Z"
COMPLETED, AFTER = "2026-01-05T09:30:00.900Z", "2026-01-05T09:30:00Z"
ALL = {"trusted_key_ids": [SIGNER.fingerprint], "verdict_text_hashes": TEXTS, "abstained_ids": ["R02"]}


def root(ids: list[str]) -> str:
    return MerkleTree([f"{i}:verdict".encode() for i in ids]).root.hex() if ids else sha256_hex("")


def pair(ids=None, *, issued=BEFORE, key=SIGNER, comp_key=None, before_signing=None, **over):
    exp = build_expected(
        run_id="run-1", org_id_sha256=sha256_hex("org"), source_document_sha256=sha256_hex("doc"),
        extractor_version="1", extractor_config_sha256=sha256_hex("cfg"), spec_id="TS 38.331",
        spec_version="18.3.0", spec_release="Rel-18", items=[(i, TEXTS[i]) for i in IDS],
    )
    exp.created_at = min(issued, BEFORE)
    sign_manifest(exp, key, issued_at=issued)
    ids = IDS if ids is None else ids
    comp = CompletionManifest(**{
        "expected_manifest_sha256": manifest_sha256(exp),
        **{f: getattr(exp, f) for f in ("run_id", "org_id_sha256", "source_document_sha256", "spec_id", "spec_version", "spec_release")},
        "verdict_ids": ids, "verdict_count": len(ids), "committed_count": len(IDS), "abstention_count": 1,
        "merkle_root": root(ids), "calibration_version": "v1", "model_ids": {"assessor": "a"},
        "started_at": STARTED, "completed_at": COMPLETED, "status": "complete", **over,
    })
    sign_manifest(comp, comp_key or key, issued_at=AFTER)
    return exp.model_dump(), comp.model_dump()


def case(name, manifests, *, fails=(), not_checked=(), succeeded=True, **inputs):
    exp, comp = manifests
    given = {**ALL, "recomputed_merkle_root": comp["merkle_root"], **inputs}
    return {"name": name, "expected": exp, "completion": comp, "inputs": given,
            "outcome": {"fails": sorted(fails), "not_checked": sorted(not_checked), "succeeded": succeeded}}


def main() -> None:
    tampered = pair()
    tampered[1]["abstention_count"] = 0
    cases = [
        case("a clean run", pair()),
        case("a failed run with complete evidence", pair(status="failed"), succeeded=False),
        case("a partial run with an omission", pair(["R01", "R02", "R03"], status="partial"),
             fails=["cardinality", "no_omissions"], succeeded=False),
        case("an unknown status is not a success", pair(status="COMPLETE"), succeeded=False),
        case("the commitment is dated after the run", pair(issued="2026-01-05T09:30:00Z", started_at=STARTED), fails=["chronology"]),
        case("the run ends before it starts", pair(started_at="2026-01-05T09:20:00Z", completed_at="2026-01-05T09:10:00Z"), fails=["chronology"]),
        case("a date without a timezone", pair(started_at="2026-01-05T09:00:05"), fails=["chronology"]),
        case("committed_count is wrong", pair(committed_count=99), fails=["counters"]),
        case("abstention_count is wrong", pair(abstention_count=0), fails=["counters"]),
        case("more abstentions than verdicts", pair(abstention_count=5), fails=["counters"], not_checked=[], abstained_ids=None),
        case("an abstention without a verdict", pair(["R01", "R03", "Ré-04"]), fails=["cardinality", "counters", "no_omissions"]),
        case("a duplicate hides an omission", pair(["R01", "R02", "R02", "R03"]), fails=["no_duplicates", "no_omissions", "ordering"]),
        case("a verdict nobody committed to", pair([*IDS, "R99"]), fails=["cardinality", "no_surplus"]),
        case("another order", pair(["R02", "R01", "R03", "Ré-04"]), fails=["ordering"]),
        case("another text under a kept id", pair(), fails=["identifier_integrity"],
             verdict_text_hashes={**TEXTS, "R03": sha256_hex("something else")}),
        case("another Merkle root", pair(), fails=["set_integrity"], recomputed_merkle_root="0" * 64),
        case("an unknown Merkle scheme", pair(merkle_scheme="other-v9"), fails=["set_integrity"]),
        case("another tenant", pair(org_id_sha256=sha256_hex("other org")), fails=["manifest_binding"]),
        case("another expected manifest", pair(expected_manifest_sha256="0" * 64), fails=["manifest_binding"]),
        case("altered after signing", tampered, fails=["counters", "signatures"]),
        case("signed by a key that is not trusted", pair(comp_key=OTHER), fails=["signer_trust"]),
        case("nobody is trusted", pair(), fails=["signer_trust"], trusted_key_ids=[]),
        case("no trust list: valid signatures, unknown signer", pair(), not_checked=["signer_trust"], trusted_key_ids=None),
        case("nothing supplied", pair(), not_checked=["counters", "identifier_integrity", "set_integrity", "signer_trust"],
             trusted_key_ids=None, verdict_text_hashes=None, abstained_ids=None, recomputed_merkle_root=None),
    ]
    text = json.dumps({"schema": "vidimus.test-vectors.run-manifest.v1", "cases": cases}, indent=1, ensure_ascii=False)
    OUT.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
