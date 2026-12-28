"""Retrospective attestation. Keys are RFC 8032 test vectors 1 and 2: published, so none is created and none may sign anything real."""
import hashlib
import json

import pytest

from research.tracking import reattest as r
from vidimus.audit.keys import KeyPair

SEEDS = ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
         "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")


def key(i):
    from cryptography.hazmat.primitives import serialization as s
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    k = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(SEEDS[i]))
    raw = k.public_key().public_bytes(s.Encoding.Raw, s.PublicFormat.Raw)
    return KeyPair(private_key=k, public_key=k.public_key(), fingerprint=hashlib.sha256(raw).hexdigest())


def pem(kp, path):
    from cryptography.hazmat.primitives import serialization as s
    path.write_bytes(kp.private_key.private_bytes(s.Encoding.PEM, s.PrivateFormat.PKCS8, s.NoEncryption()))
    path.chmod(0o600)  # owner-only, as a private key file should be (and as load_keypair may require)
    return path


def listed(kp, when="2020-01-01T00:00:00Z"):
    return [{"key_id": kp.fingerprint, "public_key": kp.public_key_hex, "registered_utc": when}]


@pytest.fixture
def world(tmp_path):
    (tmp_path / "final.json").write_text('{"arms": 6}')
    (tmp_path / "old.json").write_text('{"arms": 4}')
    record = {"schema": "x", "phase_digests": {"b4": r.file_sha256(tmp_path / "old.json")}}
    signed = r.sign({**record, "schema": r.SCHEMA}, key(0))
    (tmp_path / "record.json").write_text(json.dumps(signed))
    plan = {"historical_records": ["record.json"], "experiments": {"B4": {"result": "negative", "files": ["final.json", "old.json"]}}}
    return tmp_path, plan


def test_statement_shows_which_file_the_old_record_really_covers(world):
    root, plan = world
    files = {f["file"]: f for f in r.prepare(plan, root, listed(key(0)))["experiments"]["B4"]["files"]}
    assert files["old.json"]["covered_by_historical_record"] == ["record.json"]
    assert files["final.json"]["covered_by_historical_record"] == []


def test_sign_then_verify_and_three_separate_answers(world):
    root, plan = world
    signed = r.sign(r.prepare(plan, root, listed(key(0))), key(1))
    v = r.verify(signed, root, listed(key(1)))
    assert v["integrity"]["ok"] and v["identity"]["listed_before_signing"]
    assert v["time"]["independent_proof"] is None
    unknown = r.verify(signed, root, listed(key(0)))
    assert unknown["integrity"]["ok"] and not unknown["identity"]["listed"]


def test_a_changed_file_breaks_integrity_only(world):
    root, plan = world
    signed = r.sign(r.prepare(plan, root, []), key(1))
    (root / "final.json").write_text('{"arms": 7}')
    v = r.verify(signed, root, listed(key(1)))
    assert v["integrity"]["files_missing_or_changed"] == ["final.json"] and not v["integrity"]["ok"]
    assert v["identity"]["listed"]


def test_an_edited_statement_is_refused(world):
    root, plan = world
    signed = r.sign(r.prepare(plan, root, []), key(1))
    signed["experiments"]["B4"]["result"] = "positive"
    assert not r.verify(signed, root, listed(key(1)))["integrity"]["ok"]


def test_a_key_listed_while_it_signs_is_not_listed_before():
    rec = {"key_id": key(0).fingerprint, "public_key": key(0).public_key_hex, "issued_at": "2026-12-22T04:53:04Z"}
    i = r.identity(rec, listed(key(0), "2026-12-22T04:53:04Z"))
    assert i["listed"] and not i["listed_before_signing"] and i["lead_seconds"] == 0


def test_signing_needs_an_existing_listed_key_and_creates_none(tmp_path):
    trusted = tmp_path / "trusted.json"
    trusted.write_text(json.dumps({"keys": listed(key(0))}))
    with pytest.raises(SystemExit, match="never creates"):
        r.load_signer(tmp_path / "absent.pem", trusted)
    with pytest.raises(SystemExit, match="not in"):
        r.load_signer(pem(key(1), tmp_path / "k1.pem"), trusted)
    assert r.load_signer(pem(key(0), tmp_path / "k0.pem"), trusted).fingerprint == key(0).fingerprint
    assert not (tmp_path / "absent.pem").exists()


def test_nothing_is_overwritten(tmp_path):
    p = tmp_path / "a.json"
    r.write_new(p, {"a": 1})
    with pytest.raises(FileExistsError):
        r.write_new(p, {"a": 2})
    assert json.loads(p.read_text()) == {"a": 1}


def test_the_pipelines_refuse_to_make_a_key(tmp_path, monkeypatch):
    from research.adapt import pipeline
    monkeypatch.setattr(pipeline, "WORK", tmp_path)
    monkeypatch.delenv("AIB_SIGNING_KEY_FILE", raising=False)
    with pytest.raises(SystemExit):
        pipeline.ensure_signing_key()
    assert list(tmp_path.iterdir()) == []


def test_no_research_stage_generates_a_key():
    from pathlib import Path
    root = Path(r.__file__).resolve().parents[1]
    hits = [str(p.relative_to(root)) for p in root.rglob("*.py")
            if "tests" not in p.parts and "generate_keypair(" in p.read_text() and p.name != "verify.py"]
    assert hits == []


def test_the_adapt_format_is_intact_and_named(tmp_path):
    from research.adapt.pipeline import sign_payload
    rec = sign_payload(key(0), {"schema": "adapt", "x": 1})
    i = r.integrity(rec)
    assert i["ok"] and i["format"].startswith("key_id added") and i["key_id_matches_embedded_key"]
    rec["x"] = 2
    assert not r.integrity(rec)["ok"]
    forged = sign_payload(key(0), {"schema": "adapt"})
    forged["key_id"] = key(1).fingerprint
    assert not r.integrity(forged)["ok"]


def test_a_list_with_two_current_keys_is_refused(tmp_path):
    trusted = tmp_path / "trusted.json"
    trusted.write_text(json.dumps({"keys": listed(key(0)) + listed(key(1))}))
    with pytest.raises(SystemExit, match="not a valid trusted-key list"):
        r.load_signer(pem(key(0), tmp_path / "k0.pem"), trusted)


def test_b7_and_b8_check_the_key_before_their_compute_stages(monkeypatch):
    import sys

    from research.infer import pipeline as infer
    from research.interp import pipeline as interp
    for mod, argv in ((interp, ["interp", "all", "--base-run", "r", "--examples", "e", "--data-dir", "d"]),
                      (infer, ["infer", "all", "--base-run", "r", "--data-dir", "d"])):
        ran = []
        monkeypatch.setattr(mod, "STAGES", {s: (lambda a, s=s, ran=ran: ran.append(s) or 0) for s in mod.ORDER})
        monkeypatch.setattr(mod, "ensure_signing_key", lambda: (_ for _ in ()).throw(SystemExit("no key")))
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit, match="no key"):
            mod.main()
        assert ran == [], f"{mod.__name__} ran {ran} before checking the key"
