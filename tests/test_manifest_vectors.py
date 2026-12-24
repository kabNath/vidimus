"""The vectors shared with the independent verifier (verifier/test.mjs reads the same file).

The outcomes are written in verifier/make_manifest_examples.py, not computed by either implementation.
"""

from __future__ import annotations

import copy
import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from vidimus.audit.keys import generate_keypair
from vidimus.audit.manifest import (
    CHECKS,
    CompletionManifest,
    ExpectedManifest,
    manifest_sha256,
    reconcile,
    sign_manifest,
)

ROOT = Path(__file__).resolve().parent.parent
DOC = json.loads((ROOT / "verifier/examples/manifests.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", DOC["cases"], ids=lambda c: c["name"])
def test_vector(case) -> None:
    expected = ExpectedManifest(**case["expected"])
    completion = CompletionManifest(**case["completion"])
    rep = reconcile(expected, completion, **case["inputs"])
    want = case["outcome"]
    got = {
        o: sorted(c.name for c in rep.checks if c.outcome == o) for o in ("failed", "not_checked")
    }
    assert got == {"failed": want["fails"], "not_checked": want["not_checked"]}
    assert rep.execution.succeeded is want["succeeded"]
    clean = not want["fails"] and not want["not_checked"]
    assert rep.evidence_complete is clean
    assert rep.complete is (clean and want["succeeded"])


def test_every_check_has_a_vector_that_fails_it() -> None:
    assert {n for c in DOC["cases"] for n in c["outcome"]["fails"]} == set(CHECKS)


def _outcome(case) -> dict:
    rep = reconcile(
        ExpectedManifest(**case["expected"]),
        CompletionManifest(**case["completion"]),
        **case["inputs"],
    )
    return {
        "fails": sorted(c.name for c in rep.checks if c.outcome == "failed"),
        "not_checked": sorted(c.name for c in rep.checks if c.outcome == "not_checked"),
        "succeeded": rep.execution.succeeded,
        "evidence_complete": rep.evidence_complete,
        "complete": rep.complete,
    }


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_both_implementations_agree_on_random_runs() -> None:
    """Random edits, half of them signed again, so that both the signatures and
    what lies behind them are exercised."""
    rng = random.Random(20261224)
    kp = generate_keypair()
    dates = [
        "2026-01-05T09:00:00Z",
        "2026-01-05T09:00:00.999Z",
        "2026-01-05T17:00:01+08:00",
        "2026-01-05T09:30:00Z",
        "2026-01-05",
        "",
    ]
    edits = {
        "expected": {
            "created_at": dates,
            "expected_count": [0, 3, 4],
            "expected_ids": [["R01"], ["R01", "R02", "R03", "Ré-04"], ["R01", "R01"], []],
            "spec_version": ["18.3.0", "19.0.0"],
        },
        "completion": {
            "verdict_ids": [["R01", "R02", "R03", "Ré-04"], ["R02", "R01"], ["R01", "R01"], []],
            "verdict_count": [0, 2, 4],
            "committed_count": [3, 4],
            "abstention_count": [0, 1, 2, 9],
            "started_at": dates,
            "completed_at": dates,
            "status": ["complete", "failed", "partial", "?"],
            "merkle_scheme": ["rfc6962-v1", "x"],
            "run_id": ["run-1", "run-2"],
        },
    }
    cases = []
    for _ in range(400):
        case = copy.deepcopy(DOC["cases"][0])
        for side in ("expected", "completion"):
            for name, values in edits[side].items():
                if rng.random() < 0.15:
                    case[side][name] = copy.deepcopy(rng.choice(values))
        if rng.random() < 0.5:
            exp = ExpectedManifest(**case["expected"])
            comp = CompletionManifest(**case["completion"])
            sign_manifest(exp, kp, issued_at=rng.choice(dates[:4]))
            comp.expected_manifest_sha256 = manifest_sha256(exp)
            sign_manifest(comp, kp, issued_at=rng.choice(dates[:4]))
            case["expected"], case["completion"] = exp.model_dump(), comp.model_dump()
            case["inputs"]["trusted_key_ids"] = rng.choice([None, [], [kp.fingerprint]])
        case["inputs"]["abstained_ids"] = rng.choice([None, [], ["R02"], ["R02", "R02"], ["R9"]])
        cases.append(case)

    r = subprocess.run(
        ["node", str(ROOT / "verifier/test.mjs"), "--manifests"],
        input=json.dumps(cases).encode("utf-8"),
        capture_output=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    ours = [_outcome(c) for c in cases]
    assert json.loads(r.stdout.decode("utf-8")) == ours
    # The comparison means something only if the runs vary.
    assert any(o["complete"] for o in ours)
    assert {n for o in ours for n in o["fails"]} >= set(CHECKS) - {"identifier_integrity"}
