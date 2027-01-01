"""The unsigned verify path: allowed only against an expected digest, and recorded as UNSIGNED."""

import argparse
import json

import pytest

pytest.importorskip("torch")

from research.posttrain import pipeline


def _args(tmp_path, sha):
    return argparse.Namespace(run_dir=str(tmp_path), checkpoint_sha256=sha, allow_unsigned=True, trusted_keys=None)


def _inspect(sha):
    def f(path, *, expected_sha256=None):
        return {"sha256": sha, "sha256_matches_expected": sha == expected_sha256, "model": {"all_finite": True, "parameters": 3}}
    return f


def test_refuses_without_an_expected_digest(tmp_path):
    (tmp_path / "checkpoint.pt").write_bytes(b"x")
    with pytest.raises(SystemExit):
        pipeline._verify_unsigned(_args(tmp_path, None), tmp_path, _inspect("a" * 64))


def test_refuses_a_checkpoint_that_does_not_match(tmp_path):
    (tmp_path / "checkpoint.pt").write_bytes(b"x")
    with pytest.raises(SystemExit):
        pipeline._verify_unsigned(_args(tmp_path, "b" * 64), tmp_path, _inspect("a" * 64))


def test_records_unsigned_and_unattributed(tmp_path):
    (tmp_path / "checkpoint.pt").write_bytes(b"x")
    assert pipeline._verify_unsigned(_args(tmp_path, "a" * 64), tmp_path, _inspect("a" * 64)) == 0
    rec = json.loads(next(tmp_path.rglob("verify.json")).read_text())
    prov = rec["provenance"] if "provenance" in rec else rec["data"]["provenance"]
    assert prov["verdict"].startswith("UNSIGNED") and prov["signed"] is False
    assert prov["identity"]["identity_established"] is False


def test_card_gives_no_checkout_command_without_a_recorded_commit():
    from research.posttrain import cards
    card = cards.model_card(verify={"provenance": {"verdict": pipeline.UNSIGNED_VERDICT}}, plots={}, evaluate={},
                            export={}, generate={})
    assert "git checkout" not in card
    assert "recorded no code commit" in card


def test_release_reads_an_unsigned_ladder_run_from_its_receipt(tmp_path):
    from research.posttrain import release
    receipt = {"plan": {"rung": "124m", "seed": 1234, "started_utc": "2026-12-30T12:14:07Z",
                        "code": {"commit": "a" * 40, "dirty": False, "ladder_py_sha256": "b" * 64}},
               "wall_hours": 1.2, "tokens_seen": 10, "steps_completed": 2}
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    rec = release._ladder_record(tmp_path)
    assert rec["git"]["commit"] == "a" * 40
    assert any("b" * 64 in line for line in rec["code_notes"])
    assert "python -m research.launch.ladder run 124m 1234 --anchor-rerun" in rec["reproduction"]
    from research.posttrain import cards
    card = cards.model_card(verify={"provenance": {"verdict": pipeline.UNSIGNED_VERDICT}}, plots={}, evaluate={},
                            export={}, generate={}, record=rec, reproduction=rec["reproduction"])
    assert "run_overnight" not in card and "--anchor-rerun" in card
