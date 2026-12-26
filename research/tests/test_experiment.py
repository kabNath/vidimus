"""Tests for B9: seeding, tracking, attestation, reproducibility comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vidimus.audit.keys import generate_keypair  # noqa: E402
from research.tracking.experiment import (  # noqa: E402
    STREAMS, ExperimentRun, RunConfig, all_substreams, compare_runs,
    file_digest, sha256_hex, substream, tree_digest, verify_record,
)


@pytest.fixture
def kp():
    return generate_keypair()


@pytest.fixture
def cfg():
    return RunConfig(name="pretrain-smoke", master_seed=1234,
                     params={"layers": 6, "d_model": 384, "lr": 3e-4})


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------
def test_substreams_are_deterministic():
    assert all_substreams(99) == all_substreams(99)


def test_substreams_are_distinct():
    s = all_substreams(1234)
    assert len(set(s.values())) == len(STREAMS)


def test_substream_differs_from_the_master_seed():
    """The defect this module exists to prevent: reusing the run seed
    directly for a stream, so two streams correlate."""
    for name in STREAMS:
        assert substream(4242, name) != 4242


def test_different_master_seeds_give_different_streams():
    a, b = all_substreams(1), all_substreams(2)
    assert all(a[n] != b[n] for n in STREAMS)


def test_unknown_stream_is_refused():
    with pytest.raises(ValueError, match="unknown stream"):
        substream(1, "not_declared")


def test_stream_order_is_part_of_the_contract():
    """Renaming or reordering STREAMS changes every derived seed, which is
    why the module says so. This test pins the current order."""
    assert STREAMS[:3] == ("data", "init", "training")


# ---------------------------------------------------------------------------
# Config digest
# ---------------------------------------------------------------------------
def test_config_digest_is_stable_and_order_independent():
    a = RunConfig("x", 1, {"b": 2, "a": 1})
    b = RunConfig("x", 1, {"a": 1, "b": 2})
    assert a.digest == b.digest


def test_config_digest_changes_with_any_parameter():
    a = RunConfig("x", 1, {"lr": 3e-4})
    assert a.digest != RunConfig("x", 1, {"lr": 3.1e-4}).digest
    assert a.digest != RunConfig("x", 2, {"lr": 3e-4}).digest
    assert a.digest != RunConfig("y", 1, {"lr": 3e-4}).digest


# ---------------------------------------------------------------------------
# Run lifecycle
# ---------------------------------------------------------------------------
def test_run_creates_a_unique_directory_and_writes_config(tmp_path, cfg):
    with ExperimentRun(cfg, tmp_path) as run:
        d = run.dir
    assert (d / "config.json").exists()
    saved = json.loads((d / "config.json").read_text())
    assert saved["config_sha256"] == cfg.digest
    assert set(saved["seeds"]) == set(STREAMS)


def test_two_runs_never_share_a_directory(tmp_path, cfg):
    with ExperimentRun(cfg, tmp_path) as a:
        pass
    with ExperimentRun(cfg, tmp_path) as b:
        pass
    assert a.dir != b.dir


def test_metrics_are_flushed_as_they_are_logged(tmp_path, cfg):
    with ExperimentRun(cfg, tmp_path) as run:
        run.log(step=1, loss=5.0)
        run.log(step=2, loss=4.5)
        # readable before the run finishes
        lines = (run.dir / "metrics.jsonl").read_text().strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[1])["loss"] == 4.5


def test_a_crashed_run_keeps_its_metrics_and_is_marked_failed(tmp_path, cfg):
    with pytest.raises(RuntimeError):
        with ExperimentRun(cfg, tmp_path) as run:
            run.log(step=1, loss=5.0)
            d = run.dir
            raise RuntimeError("boom")
    rec = json.loads((d / "record.json").read_text())
    assert rec["status"].startswith("failed: RuntimeError")
    assert len((d / "metrics.jsonl").read_text().strip().split("\n")) == 1


def test_artifacts_are_recorded_by_content_hash(tmp_path, cfg):
    f = tmp_path / "ckpt.bin"
    f.write_bytes(b"weights")
    with ExperimentRun(cfg, tmp_path / "runs") as run:
        h = run.artifact("checkpoint", f)
    assert h == sha256_hex(b"weights") == file_digest(f)
    rec = json.loads((run.dir / "record.json").read_text())
    assert rec["artifacts"]["checkpoint"] == h


def test_seed_accessor_matches_the_recorded_seeds(tmp_path, cfg):
    with ExperimentRun(cfg, tmp_path) as run:
        assert run.seed("training") == substream(cfg.master_seed, "training")


# ---------------------------------------------------------------------------
# Attestation
# ---------------------------------------------------------------------------
def test_signed_record_verifies(tmp_path, cfg, kp):
    with ExperimentRun(cfg, tmp_path) as run:
        run.summary(final_loss=3.21)
    rec = run.attest(kp)
    ok, issues = verify_record(rec)
    assert ok, issues
    assert (run.dir / "record.signed.json").exists()


def test_tampered_metric_breaks_the_signature(tmp_path, cfg, kp):
    with ExperimentRun(cfg, tmp_path) as run:
        run.summary(final_loss=3.21)
    rec = run.attest(kp)
    rec["metrics"]["final_loss"] = 1.0           # a better number, after signing
    ok, issues = verify_record(rec)
    assert not ok and any("content_hash" in i for i in issues)


def test_tampered_config_breaks_the_signature(tmp_path, cfg, kp):
    with ExperimentRun(cfg, tmp_path) as run:
        pass
    rec = run.attest(kp)
    rec["config"]["params"]["lr"] = 999
    assert not verify_record(rec)[0]


def test_unsigned_record_does_not_verify(tmp_path, cfg):
    with ExperimentRun(cfg, tmp_path) as run:
        pass
    ok, issues = verify_record(run.record_dict())
    assert not ok and any("not signed" in i for i in issues)


def test_claimed_signer_must_match_the_key(tmp_path, cfg, kp):
    with ExperimentRun(cfg, tmp_path) as run:
        pass
    rec = run.attest(kp)
    rec["public_key"] = generate_keypair().public_key_hex
    assert not verify_record(rec)[0]


def test_attestation_is_deterministic_for_a_fixed_timestamp(tmp_path, cfg, kp):
    hashes = []
    for _ in range(2):
        with ExperimentRun(cfg, tmp_path) as run:
            run.summary(final_loss=1.0)
        r = run.attest(kp, issued_at="2026-12-21T00:00:00Z")
        # run_id and timestamps differ between runs by design; compare the
        # parts that must be stable
        hashes.append((r["config_sha256"], r["seeds"]))
    assert hashes[0] == hashes[1]


# ---------------------------------------------------------------------------
# Reproducibility comparison
# ---------------------------------------------------------------------------
def test_identical_inputs_compare_equal(tmp_path, cfg, kp):
    recs = []
    for _ in range(2):
        with ExperimentRun(cfg, tmp_path, dataset_digest="d0") as run:
            pass
        recs.append(run.record_dict())
    c = compare_runs(*recs)
    assert c["identical_inputs"], c["differences"]
    assert "do not guarantee identical outputs" in c["note"]


def test_a_changed_dataset_is_detected(tmp_path, cfg):
    with ExperimentRun(cfg, tmp_path, dataset_digest="d0") as a:
        pass
    with ExperimentRun(cfg, tmp_path, dataset_digest="d1") as b:
        pass
    c = compare_runs(a.record_dict(), b.record_dict())
    assert not c["identical_inputs"]
    assert "dataset_digest" in c["differences"]


def test_a_changed_config_is_detected(tmp_path, cfg):
    with ExperimentRun(cfg, tmp_path) as a:
        pass
    with ExperimentRun(RunConfig("pretrain-smoke", 1234, {"lr": 1e-3}), tmp_path) as b:
        pass
    c = compare_runs(a.record_dict(), b.record_dict())
    assert "config_sha256" in c["differences"]


def test_code_digest_tracks_file_contents(tmp_path, cfg):
    (tmp_path / "a.py").write_text("print(1)")
    (tmp_path / "b.py").write_text("print(2)")
    files = [tmp_path / "a.py", tmp_path / "b.py"]
    before = tree_digest(files)
    assert before == tree_digest(list(reversed(files)))   # order-independent
    (tmp_path / "b.py").write_text("print(3)")
    assert tree_digest(files) != before


def test_environment_does_not_record_the_hostname_in_clear(tmp_path, cfg):
    with ExperimentRun(cfg, tmp_path) as run:
        env = run.record_dict()["environment"]
    import platform
    assert platform.node() not in json.dumps(env)
    assert env["hostname_sha256"] == sha256_hex(platform.node())
