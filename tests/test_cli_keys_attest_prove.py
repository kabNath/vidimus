"""In-process tests of the `keys`, `attest` and `prove` commands, especially their refusals.

tests/test_persistence.py runs the happy paths in subprocesses; these tests check, in the same
process, which key is used for signing and that every refusal exits non-zero without writing
an attestation or printing a proof.
"""

from __future__ import annotations

import os
import stat
from datetime import timedelta
from pathlib import Path

import pytest
from click.testing import CliRunner

import vidimus
from vidimus.audit.attest import verify
from vidimus.audit.keys import generate_keypair, save_keypair
from vidimus.audit.schemas import Attestation
from vidimus.cli.main import _parse_duration, cli
from vidimus.config import get_config, reset_config

WS = "cli-ws"


@pytest.fixture(autouse=True)
def fresh_config(tmp_path: Path) -> None:
    reset_config()
    vidimus.init(workspace=WS, judges=["stub:a", "stub:b"], home_dir=tmp_path)


def _invoke(*args: str):  # type: ignore[no-untyped-def]
    return CliRunner().invoke(cli, list(args))


def _record(n: int = 3) -> None:
    @vidimus.audit
    def agent(q: str) -> str:
        return f"a: {q}"

    for i in range(n):
        agent(f"q{i}")


def _keys_dir(tmp_path: Path) -> Path:
    return tmp_path / "keys"


class TestKeys:
    def test_list_without_keys_dir_says_so(self) -> None:
        r = _invoke("keys", "list")
        assert r.exit_code == 0
        assert "no keys yet" in r.output

    def test_list_with_empty_keys_dir_says_so(self, tmp_path: Path) -> None:
        _keys_dir(tmp_path).mkdir()
        r = _invoke("keys", "list")
        assert r.exit_code == 0
        assert "no keys yet" in r.output

    def test_generate_writes_a_private_key_readable_only_by_its_owner(self, tmp_path: Path) -> None:
        r = _invoke("keys", "generate")
        assert r.exit_code == 0, r.output
        (priv,) = _keys_dir(tmp_path).glob("*.priv.pem")
        fp = priv.name.removesuffix(".priv.pem")
        assert f"new key: {fp}" in r.output
        assert (_keys_dir(tmp_path) / f"{fp}.pub.pem").exists()
        if os.name != "nt":
            assert stat.S_IMODE(priv.stat().st_mode) == 0o600
        listed = _invoke("keys", "list")
        assert listed.exit_code == 0
        assert fp[:32] in listed.output


class TestAttestCommand:
    def test_no_key_refuses_and_writes_nothing(self, tmp_path: Path) -> None:
        _record()
        out = tmp_path / "att.json"
        r = _invoke("attest", "--since", "1h", "-o", str(out))
        assert r.exit_code == 2
        assert "no keys found" in r.output
        assert not out.exists()

    def test_unknown_key_fingerprint_refuses_and_writes_nothing(self, tmp_path: Path) -> None:
        _record()
        save_keypair(generate_keypair(), _keys_dir(tmp_path))
        out = tmp_path / "att.json"
        r = _invoke("attest", "--since", "1h", "-o", str(out), "--key", "f" * 64)
        assert r.exit_code == 2
        assert "not found" in r.output
        assert not out.exists()

    def test_empty_window_exits_1_and_writes_nothing(self, tmp_path: Path) -> None:
        save_keypair(generate_keypair(), _keys_dir(tmp_path))
        out = tmp_path / "att.json"
        r = _invoke("attest", "--since", "1h", "-o", str(out))
        assert r.exit_code == 1
        assert "No traces found" in r.output
        assert not out.exists()

    def test_bad_duration_is_a_usage_error(self, tmp_path: Path) -> None:
        save_keypair(generate_keypair(), _keys_dir(tmp_path))
        r = _invoke("attest", "--since", "yesterday", "-o", str(tmp_path / "a.json"))
        assert r.exit_code != 0
        assert "cannot parse duration" in r.output

    def test_explicit_key_signs_with_that_key(self, tmp_path: Path) -> None:
        _record()
        first, second = generate_keypair(), generate_keypair()
        save_keypair(first, _keys_dir(tmp_path))
        save_keypair(second, _keys_dir(tmp_path))
        out = tmp_path / "att.json"
        r = _invoke(
            "attest", "--since", "1h", "-o", str(out), "--key", second.fingerprint,
            "--judges", "stub:x,stub:y", "--seed", "7",
        )  # fmt: skip
        assert r.exit_code == 0, r.output
        att = Attestation.model_validate_json(out.read_text(encoding="utf-8"))
        assert att.issuer_pubkey_fingerprint == second.fingerprint
        assert att.metrics[0].judges == ["stub:x", "stub:y"]
        assert att.trace_count == 3
        ok, issues, _ = verify(att, trusted_keys=[second.fingerprint])
        assert ok, issues


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("30s", timedelta(seconds=30)),
        ("15m", timedelta(minutes=15)),
        (" 24h ", timedelta(hours=24)),
        ("7 d", timedelta(days=7)),
    ],
)
def test_parse_duration_accepts_documented_units(text: str, expected: timedelta) -> None:
    assert _parse_duration(text) == expected


@pytest.mark.parametrize("text", ["", "h", "1w", "-1h", "1.5h", "1h30m"])
def test_parse_duration_rejects_anything_else(text: str) -> None:
    import click

    with pytest.raises(click.BadParameter):
        _parse_duration(text)


class TestProveRefusals:
    def _attestation(self, tmp_path: Path) -> tuple[Attestation, Path]:
        _record()
        kp = generate_keypair()
        save_keypair(kp, _keys_dir(tmp_path))
        out = tmp_path / "att.json"
        r = _invoke("attest", "--since", "1h", "-o", str(out), "--seed", "1")
        assert r.exit_code == 0, r.output
        return Attestation.model_validate_json(out.read_text(encoding="utf-8")), out

    def _traces(self, att: Attestation) -> list:  # type: ignore[type-arg]
        return get_config().store.list_traces(
            workspace=att.workspace, start=att.period_start, end=att.period_end
        )

    def test_unknown_trace_id_exits_1_without_a_proof(self, tmp_path: Path) -> None:
        _, path = self._attestation(tmp_path)
        r = _invoke("prove", "no-such-trace", "--against", str(path))
        assert r.exit_code == 1
        assert "not found in store" in r.output
        assert "Inclusion proof" not in r.output

    def test_legacy_scheme_is_refused(self, tmp_path: Path) -> None:
        att, path = self._attestation(tmp_path)
        legacy = att.model_copy(update={"merkle_scheme": "legacy-duplicate"})
        path.write_text(legacy.model_dump_json(), encoding="utf-8")
        r = _invoke("prove", self._traces(att)[0].trace_id, "--against", str(path))
        assert r.exit_code == 2
        assert "only supported for rfc6962-v1" in r.output
        assert "Inclusion proof" not in r.output

    def test_store_modified_after_attestation_is_refused(self, tmp_path: Path) -> None:
        att, path = self._attestation(tmp_path)
        target = self._traces(att)[0]
        # A trace added to the attested window changes the rebuilt root.
        extra = target.model_copy(update={"trace_id": "zzzz-added-later"})
        get_config().store.add_trace(extra)
        r = _invoke("prove", target.trace_id, "--against", str(path))
        assert r.exit_code == 2
        assert "does not match attestation root" in r.output
        assert "Inclusion proof" not in r.output


def test_version_command_prints_the_package_version() -> None:
    r = _invoke("version")
    assert r.exit_code == 0
    assert r.output.strip() == f"vidimus {vidimus.__version__}"
