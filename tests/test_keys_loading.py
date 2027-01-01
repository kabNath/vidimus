"""Key files: round trips, and refusal of keys that are not Ed25519.

Throwaway keys generated in a temporary directory; no real signing key is read.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from vidimus.audit.keys import (
    generate_keypair,
    load_keypair,
    load_public_key,
    public_key_from_hex,
    save_keypair,
)


def _ec_pems() -> tuple[bytes, bytes]:
    key = ec.generate_private_key(ec.SECP256R1())
    priv = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    pub = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return priv, pub


def test_saved_keypair_loads_back_with_the_same_fingerprint(tmp_path: Path) -> None:
    kp = generate_keypair()
    priv, pub = save_keypair(kp, tmp_path)
    assert priv.name == f"{kp.fingerprint}.priv.pem"
    loaded = load_keypair(priv)
    assert loaded.fingerprint == kp.fingerprint
    assert loaded.public_key_hex == kp.public_key_hex
    public, fp = load_public_key(pub)
    assert fp == kp.fingerprint
    assert fp == hashlib.sha256(bytes.fromhex(kp.public_key_hex)).hexdigest()
    assert public.public_bytes_raw().hex() == kp.public_key_hex


def test_non_ed25519_private_key_is_refused(tmp_path: Path) -> None:
    priv, _ = _ec_pems()
    path = tmp_path / "ec.priv.pem"
    path.write_bytes(priv)
    path.chmod(0o600)  # a private key file readable only by its owner, as load_keypair may require
    with pytest.raises(ValueError, match="not an Ed25519 private key"):
        load_keypair(path)


def test_non_ed25519_public_key_is_refused(tmp_path: Path) -> None:
    _, pub = _ec_pems()
    path = tmp_path / "ec.pub.pem"
    path.write_bytes(pub)
    with pytest.raises(ValueError, match="not an Ed25519 public key"):
        load_public_key(path)


def test_public_key_from_hex_round_trip() -> None:
    kp = generate_keypair()
    assert public_key_from_hex(kp.public_key_hex).public_bytes_raw().hex() == kp.public_key_hex


@pytest.mark.parametrize("bad", ["ab" * 31, "ab" * 33, ""])
def test_public_key_from_hex_rejects_wrong_length(bad: str) -> None:
    with pytest.raises(ValueError, match="must be 32 bytes"):
        public_key_from_hex(bad)


def test_public_key_from_hex_rejects_non_hex() -> None:
    with pytest.raises(ValueError):
        public_key_from_hex("zz" * 32)
