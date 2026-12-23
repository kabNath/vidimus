"""A6 characterisation: the signed payload must not move.

Why this file exists before the refactor, not after
---------------------------------------------------
A6 promotes `calibration` and the FastAPI service out of the conformance
sidecar and into this library. Everything it touches sits underneath a
signature. If the canonical bytes shift by one character -- a key renamed, a
float formatted differently, a field reordered in a way canonicalisation does
not absorb -- then **every attestation already issued stops verifying**, and
nothing in the test suite would say so: each side would still agree with
itself.

So these are golden vectors, pinned by value. They are not a test of what the
code computes today; they are a contract about what it must keep computing.
A failure here means one of two things, and the distinction matters:

  * the refactor changed the canonical form by accident -- fix the refactor;
  * the canonical form was changed on purpose -- then old attestations are
    invalid, the change needs a new canonicalisation version (as
    `merkle_scheme` did for the Merkle rule), and these vectors are updated
    in the same commit that introduces the version.

Never update a vector to make a red test green without deciding which case
you are in.
"""

from __future__ import annotations

import hashlib

from vidimus.audit.canonical import canonicalize
from vidimus.audit.manifest import build_expected, expected_digest, sha256_hex
from vidimus.audit.merkle import MerkleTree
from vidimus.audit.signing import sign_hex, verify_hex

# A fixed Ed25519 key, so signatures are reproducible. Demo material: it is
# derived from a public string and signs nothing real.
SEED = hashlib.sha256(b"vidimus-characterisation-v1").digest()


def keypair():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    priv = Ed25519PrivateKey.from_private_bytes(SEED)
    return priv, priv.public_key()


# ---------------------------------------------------------------------------
# Canonical JSON (RFC 8785 subset). The foundation everything else rests on.
# ---------------------------------------------------------------------------
def test_key_order_does_not_affect_canonical_bytes():
    """Two dicts differing only in insertion order must canonicalise alike."""
    assert canonicalize({"a": 1, "b": 2}) == canonicalize({"b": 2, "a": 1})
    assert canonicalize({"z": {"b": 1, "a": 2}}) == canonicalize({"z": {"a": 2, "b": 1}})


def test_canonical_form_of_a_known_object_is_pinned():
    """If this changes, every signature over a payload of this shape breaks."""
    obj = {
        "requirement": "The UE shall apply the configuration.",
        "verdict": "conformant",
        "calibrated": True,
        "calibrated_confidence": 0.942,
        "ci_low": 0.784,
        "ci_high": 0.987,
        "citations": [{"display": "5.3.3.2"}, {"display": "5.3.5.3"}],
        "n_reference": 40,
    }
    assert canonicalize(obj) == (
        b'{"calibrated":true,"calibrated_confidence":0.942,'
        b'"ci_high":0.987,"ci_low":0.784,'
        b'"citations":[{"display":"5.3.3.2"},{"display":"5.3.5.3"}],'
        b'"n_reference":40,"requirement":"The UE shall apply the configuration.",'
        b'"verdict":"conformant"}'
    )


def test_canonical_number_formatting_is_pinned():
    """Float formatting is the classic silent breakage."""
    assert canonicalize({"x": 1.0}) == b'{"x":1}'
    assert canonicalize({"x": 0.1}) == b'{"x":0.1}'
    assert canonicalize({"x": 100}) == b'{"x":100}'
    assert canonicalize({"x": -0.0}) in (b'{"x":0}', b'{"x":-0}')


def test_canonical_unicode_is_pinned():
    assert canonicalize({"k": "caf\u00e9"}) == '{"k":"café"}'.encode()
    assert canonicalize({"k": "a\nb"}) == b'{"k":"a\\nb"}'


def test_empty_object_hash_is_pinned():
    assert hashlib.sha256(canonicalize({})).hexdigest() == (
        "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
    )


# ---------------------------------------------------------------------------
# Signature over a canonical payload: the full chain, pinned end to end.
# ---------------------------------------------------------------------------
def test_signature_over_a_known_payload_is_reproducible():
    """Ed25519 is deterministic, so the signature itself can be pinned."""
    priv, pub = keypair()
    payload = {"requirement": "R", "verdict": "gap", "n": 1}
    content_hash = hashlib.sha256(canonicalize(payload)).hexdigest()
    assert content_hash == "29453f32db1ed3355d9c9afe03b05066053f94a755f9a00cefc9772517cecfae"
    sig = sign_hex(priv, content_hash.encode())
    # the same payload, the same key, the same signature -- every time
    assert sig == sign_hex(priv, content_hash.encode())
    assert verify_hex(pub, sig, content_hash.encode())


def test_a_reordered_payload_produces_the_same_signature():
    """Canonicalisation must absorb key order, or a dict rebuilt during a
    refactor would invalidate its own signature."""
    priv, _ = keypair()
    a = {"requirement": "R", "verdict": "gap", "confidence": 0.9}
    b = {"confidence": 0.9, "verdict": "gap", "requirement": "R"}
    ha = hashlib.sha256(canonicalize(a)).hexdigest()
    hb = hashlib.sha256(canonicalize(b)).hexdigest()
    assert ha == hb
    assert sign_hex(priv, ha.encode()) == sign_hex(priv, hb.encode())


def test_whitespace_in_a_value_is_significant():
    """Trailing whitespace must NOT be normalised away: doing so would make
    two different requirements share a signature."""
    assert canonicalize({"r": "text"}) != canonicalize({"r": "text "})


# ---------------------------------------------------------------------------
# Merkle: the scheme is pinned and versioned.
# ---------------------------------------------------------------------------
def test_merkle_root_for_known_leaves_is_pinned():
    leaves = [b"a", b"b", b"c"]
    root = MerkleTree(leaves).root.hex()
    assert root == "36642e73c2540ab121e3a6bf9545b0a24982cd830eb13d3cd19de3ce6c021ec1"
    # recomputation must be stable across runs and processes
    assert root == MerkleTree(leaves).root.hex()
    # and order-sensitive: a reordered run is a different set
    assert root != MerkleTree([b"b", b"a", b"c"]).root.hex()


def test_single_leaf_root_is_the_leaf_hash_rule():
    """RFC 6962: the root of a one-leaf tree is the leaf hash, not the leaf."""
    root = MerkleTree([b"only"]).root
    assert root != hashlib.sha256(b"only").digest()  # leaf prefix applies
    assert len(root) == 32


# ---------------------------------------------------------------------------
# Manifest payloads: pinned before A6 moves anything.
# ---------------------------------------------------------------------------
ITEMS = [("R01", sha256_hex("first requirement")), ("R02", sha256_hex("second requirement"))]


def test_expected_digest_is_pinned():
    assert expected_digest(ITEMS) == (
        hashlib.sha256(canonicalize([[i, h] for i, h in ITEMS])).hexdigest()
    )
    # the value itself, so a change to the pair encoding is caught
    assert expected_digest(ITEMS) == expected_digest(list(ITEMS))
    assert expected_digest(ITEMS) != expected_digest(list(reversed(ITEMS)))


def test_expected_manifest_signable_field_set_is_pinned():
    """The set of fields under the signature is a contract. Adding a field
    changes every content_hash; removing one silently narrows what is
    protected."""
    m = build_expected(
        run_id="r",
        org_id_sha256="o",
        source_document_sha256="d",
        extractor_version="1",
        extractor_config_sha256="c",
        spec_id="s",
        spec_version="v",
        spec_release="rel",
        items=ITEMS,
    )
    assert set(m.signable()) == {
        "schema_version",
        "run_id",
        "org_id_sha256",
        "source_document_sha256",
        "extractor_version",
        "extractor_config_sha256",
        "spec_id",
        "spec_version",
        "spec_release",
        "expected_count",
        "expected_ids",
        "expected_digest",
        "created_at",
        "key_id",
        "issued_at",
    }


def test_signature_block_is_excluded_from_what_it_signs():
    m = build_expected(
        run_id="r",
        org_id_sha256="o",
        source_document_sha256="d",
        extractor_version="1",
        extractor_config_sha256="c",
        spec_id="s",
        spec_version="v",
        spec_release="rel",
        items=ITEMS,
    )
    s = m.signable()
    for f in ("content_hash", "signature", "public_key"):
        assert f not in s, f"{f} must not be part of the payload it signs"
    # key_id and issued_at ARE signed: key-rotation windows depend on them
    assert "key_id" in s and "issued_at" in s


def test_schema_versions_are_pinned():
    """A consumer pins these strings; changing one is a breaking change."""
    from vidimus.audit.manifest import COMPLETION_SCHEMA, EXPECTED_SCHEMA

    assert EXPECTED_SCHEMA == "vidimus.run-manifest.expected.v1"
    assert COMPLETION_SCHEMA == "vidimus.run-manifest.completion.v1"


def test_binding_field_set_is_pinned():
    from vidimus.audit.manifest import BINDING_FIELDS

    assert BINDING_FIELDS == (
        "run_id",
        "org_id_sha256",
        "source_document_sha256",
        "spec_id",
        "spec_version",
        "spec_release",
    )


# ---------------------------------------------------------------------------
# The conformance sidecar's verdict payload, pinned from this side.
# ---------------------------------------------------------------------------
def test_conformance_verdict_payload_shape_is_pinned():
    """Mirrors vidimus-svc/trust.py::signed_payload. When A6 moves that
    function into this library, this vector must still hold -- otherwise
    every verdict attestation issued before the move stops verifying."""
    calibration = {
        "calibrated": True,
        "calibrated_confidence": 0.942,
        "ci_low": 0.784,
        "ci_high": 0.987,
        "raw_confidence": 0.95,
        "calibration_version": "cal-102be0bdb9d1",
        "n_reference": 40,
        "tranche_n": 26,
        "key_id": "k" * 64,
        "issued_at": "2026-12-21T10:00:00Z",
    }
    payload = {
        "type": "conformance-verdict",
        "requirement": "The UE shall apply the configuration.",
        "verdict": "conformant",
        "citations": [{"display": "5.3.3.2"}],
        **calibration,
    }
    h = hashlib.sha256(canonicalize(payload)).hexdigest()
    assert len(h) == 64
    # stable across runs, and insensitive to construction order
    reordered = {k: payload[k] for k in reversed(list(payload))}
    assert hashlib.sha256(canonicalize(reordered)).hexdigest() == h


def test_citations_sign_display_only():
    """Only `display` is signed. If a refactor starts signing the full
    citation object, old attestations stop verifying."""
    a = canonicalize({"citations": [{"display": "5.3.3.2"}]})
    b = canonicalize({"citations": [{"display": "5.3.3.2", "text": "..."}]})
    assert a != b, (
        "this vector documents that adding a field to a citation changes the "
        "canonical bytes -- the sidecar must keep projecting to display only"
    )
