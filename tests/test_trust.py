"""Key trust: expiry and revocation are different events.

The tests assert the distinction, because collapsing it is the defect: one
mechanism for both either disowns correct historical records or rewrites the
window silently.
"""

import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from vidimus.audit.trust import (
    TimeProof,
    TimestampVerifier,
    TrustedKeysError,
    VerifiedTimeProof,
    is_verified,
    key_id_of,
    key_status_at,
    load_trusted_keys,
    parse_time,
    verify_signed_object,
)

H = "ab" * 32  # a stand-in content hash
OTHER_H = "cd" * 32


class _Verifier(TimestampVerifier):
    """A test double that checks nothing and SAYS SO. It exists to produce a
    VerifiedTimeProof, which no caller can construct."""

    def verify(self, proof, content_hash):
        if proof.covers_hash != content_hash:
            raise ValueError("proof does not cover this content")
        return self._accept(proof, detail="test double: nothing was checked")


def _proof(at, *, covers=H, source="rfc3161"):
    return TimeProof(source=source, proven_at=at, covers_hash=covers, reference="tok")


def _verified(at, *, covers=H, source="rfc3161"):
    return _Verifier().verify(_proof(at, covers=covers, source=source), covers)


T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _iso(dt):
    return dt.isoformat().replace("+00:00", "Z")


def test_naive_timestamps_are_refused():
    """A window compared against a naive timestamp is wrong by the local
    offset, and the error is invisible to a suite that runs in one timezone."""
    with pytest.raises(ValueError, match="no timezone"):
        parse_time("2026-01-01T00:00:00")
    assert parse_time("2026-01-01T00:00:00Z") == T0


def test_a_key_that_does_not_match_its_fingerprint_is_refused():
    with pytest.raises(TrustedKeysError, match="not the fingerprint"):
        load_trusted_keys([{"key_id": "deadbeef", "public_key": "aa" * 32}])


def test_the_fingerprint_is_the_one_the_library_gives_its_keys():
    """key_id_of used to hash the hex text, so a trust list naming a real key
    was refused at load time. The tests missed it because they took their key
    ids from key_id_of itself."""
    from vidimus.audit.keys import generate_keypair

    kp = generate_keypair()
    assert key_id_of(kp.public_key_hex) == kp.fingerprint
    [k] = load_trusted_keys([{"key_id": kp.fingerprint, "public_key": kp.public_key_hex}])
    assert k.key_id == kp.fingerprint


def test_the_fingerprint_rule_is_pinned():
    # RFC 8032, 7.1, test 1: the public key; then SHA-256 of its 32 bytes.
    pub = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
    assert key_id_of(pub) == "21fe31dfa154a261626bf854046fd2271b7bed4b6abe45aa58877ef47f9721b9"


def test_a_public_key_that_is_not_hex_is_a_trust_list_error():
    with pytest.raises(TrustedKeysError, match="not hexadecimal"):
        load_trusted_keys([{"key_id": "k", "public_key": "zz"}])


@pytest.mark.parametrize(
    "s", ["", "2026-01-01", "20260101T000000Z", "2026-01-01 00:00:00Z", "2026-01-01T00:00Z", "a"]
)
def test_only_rfc3339_is_accepted_on_every_python(s):
    with pytest.raises(ValueError, match="RFC 3339"):
        parse_time(s)


def test_fractions_and_offsets_are_read_the_same_everywhere():
    want = datetime(2026, 1, 1, 9, 0, 0, 120000, tzinfo=timezone.utc)
    for s in ("2026-01-01T09:00:00.12Z", "2026-01-01T10:00:00.120000999+01:00"):
        assert parse_time(s) == want


def test_a_proof_without_a_timezone_is_refused():
    with pytest.raises(ValueError, match="timezone"):
        TimeProof(source="rfc3161", proven_at=datetime(2026, 1, 1), covers_hash=H)


def test_a_duplicate_entry_is_refused():
    kid = key_id_of("aa" * 32)
    with pytest.raises(TrustedKeysError, match="appears twice"):
        load_trusted_keys([{"key_id": kid}, {"key_id": kid}])


def test_two_current_keys_are_refused():
    """A verifier cannot say which should have signed, and an attacker holding
    either is indistinguishable from the operator."""
    with pytest.raises(TrustedKeysError, match="more than one current key"):
        load_trusted_keys([{"key_id": "a" * 8}, {"key_id": "b" * 8}])


def test_a_backwards_window_is_refused():
    with pytest.raises(TrustedKeysError, match="valid_until is before"):
        load_trusted_keys(
            [
                {
                    "key_id": "a" * 8,
                    "valid_from": _iso(T0),
                    "valid_until": _iso(T0 - timedelta(days=1)),
                }
            ]
        )


def test_revocation_without_a_reason_is_refused():
    """A revocation with no recorded reason cannot be audited, and cannot be
    told apart from an expiry entered in the wrong field."""
    with pytest.raises(TrustedKeysError, match="no revocation_reason"):
        load_trusted_keys([{"key_id": "a" * 8, "revoked_at": _iso(T0)}])


def test_compromise_after_revocation_is_refused():
    with pytest.raises(TrustedKeysError, match="compromise began after"):
        load_trusted_keys(
            [
                {
                    "key_id": "a" * 8,
                    "revoked_at": _iso(T0),
                    "compromised_from": _iso(T0 + timedelta(days=1)),
                    "revocation_reason": "test",
                }
            ]
        )


# ---------------------------------------------------------------------------
# The distinction itself
# ---------------------------------------------------------------------------
def test_a_declared_pre_expiry_date_is_not_enough_either():
    """An earlier version accepted this, arguing no adversary benefits from
    lying about an expiry. That was wrong: an expired key is frequently LESS
    protected than a live one -- retired from an HSM, archived, dropped from
    rotation -- so whoever obtains it afterwards signs today and declares a
    date inside the old window."""
    k = load_trusted_keys(
        [{"key_id": "a" * 8, "valid_from": _iso(T0), "valid_until": _iso(T0 + timedelta(days=30))}]
    )[0]
    s = key_status_at(k, T0 + timedelta(days=10), content_hash=H)
    assert s.state == "expired"
    assert s.signature_acceptable is False
    assert "LESS protected" in s.detail


def test_a_verified_proof_restores_a_pre_expiry_signature():
    k = load_trusted_keys([{"key_id": "a" * 8, "valid_until": _iso(T0 + timedelta(days=30))}])[0]
    s = key_status_at(
        k, T0 + timedelta(days=10), content_hash=H, time_proof=_verified(T0 + timedelta(days=10))
    )
    assert s.signature_acceptable is True


def test_a_signature_made_after_expiry_is_not_accepted():
    k = load_trusted_keys([{"key_id": "a" * 8, "valid_until": _iso(T0 + timedelta(days=30))}])[0]
    s = key_status_at(k, T0 + timedelta(days=31), content_hash=H)
    assert s.state == "expired" and s.signature_acceptable is False


def test_a_declared_date_alone_does_not_beat_a_revocation():
    """THE FORGERY WINDOW. issued_at is a field the signer wrote inside the
    payload the signer signed, so a holder of the stolen key sets it to any
    value. Accepting a declared pre-revocation date would let anyone with the
    key backdate their way past the revocation."""
    k = load_trusted_keys(
        [
            {
                "key_id": "a" * 8,
                "revoked_at": _iso(T0 + timedelta(days=10)),
                "revocation_reason": "laptop stolen",
            }
        ]
    )[0]
    before = key_status_at(k, T0 + timedelta(days=5), content_hash=H)
    assert before.signature_acceptable is False
    assert before.time_basis == "declared"
    assert "no time proof was supplied" in before.detail
    assert "whoever holds the key can set it to any value" in before.detail

    after = key_status_at(k, T0 + timedelta(days=11), content_hash=H)
    assert after.state == "revoked" and after.signature_acceptable is False


def test_a_verified_time_proof_restores_the_pre_revocation_signature():
    k = load_trusted_keys(
        [
            {
                "key_id": "a" * 8,
                "revoked_at": _iso(T0 + timedelta(days=10)),
                "revocation_reason": "laptop stolen",
            }
        ]
    )[0]
    s = key_status_at(
        k, T0 + timedelta(days=5), content_hash=H, time_proof=_verified(T0 + timedelta(days=5))
    )
    assert s.signature_acceptable is True
    assert s.time_basis == "rfc3161:verified"
    assert "bound to this content" in s.detail


def test_an_unverified_proof_is_not_a_proof():
    """A proof that is merely present is not a proof this verifier checked."""
    k = load_trusted_keys(
        [
            {
                "key_id": "a" * 8,
                "revoked_at": _iso(T0 + timedelta(days=10)),
                "revocation_reason": "stolen",
            }
        ]
    )[0]
    s = key_status_at(
        k, T0 + timedelta(days=5), content_hash=H, time_proof=_proof(T0 + timedelta(days=5))
    )
    assert s.signature_acceptable is False
    assert "was not verified by this verifier" in s.detail


def test_a_proof_that_places_the_document_after_the_cutoff_is_refused():
    """The proof is evidence, not an exemption: it can also contradict the
    declared date."""
    k = load_trusted_keys(
        [
            {
                "key_id": "a" * 8,
                "revoked_at": _iso(T0 + timedelta(days=10)),
                "revocation_reason": "stolen",
            }
        ]
    )[0]
    s = key_status_at(
        k,
        T0 + timedelta(days=5),
        content_hash=H,
        time_proof=_verified(T0 + timedelta(days=20), source="transparency"),
    )
    assert s.signature_acceptable is False
    assert "at or after the revoked cutoff" in s.detail


def test_no_timestamp_verifier_ships_and_the_stub_refuses_loudly():
    """A stub returning True would make a verifier believe it had checked."""
    from vidimus.audit.trust import TimestampVerifier

    with pytest.raises(NotImplementedError, match="believe it had checked"):
        TimestampVerifier().verify(_proof(T0), H)


def test_a_compromise_believed_to_predate_discovery_moves_the_cutoff_back():
    """Taking the later date would accept signatures made with a key already in
    someone else's hands."""
    k = load_trusted_keys(
        [
            {
                "key_id": "a" * 8,
                "revoked_at": _iso(T0 + timedelta(days=20)),
                "compromised_from": _iso(T0 + timedelta(days=5)),
                "revocation_reason": "credential found in a log",
            }
        ]
    )[0]

    # Day 4 is before the earlier cutoff, so it CAN stand -- but only with a
    # verified proof. A declared date alone is refused, like any other
    # pre-revocation claim.
    declared = key_status_at(k, T0 + timedelta(days=4), content_hash=H)
    assert declared.signature_acceptable is False
    assert "no time proof" in declared.detail

    proven = key_status_at(
        k,
        T0 + timedelta(days=4),
        content_hash=H,
        time_proof=_verified(T0 + timedelta(days=4), source="anchor"),
    )
    assert proven.signature_acceptable is True

    # Day 10 is after compromised_from, so even a verified proof refuses it:
    # the cutoff is the EARLIER of the two dates.
    mid = key_status_at(
        k,
        T0 + timedelta(days=10),
        content_hash=H,
        time_proof=_verified(T0 + timedelta(days=10), source="anchor"),
    )
    assert mid.signature_acceptable is False
    assert "compromised_from" in mid.detail


def test_a_key_not_yet_valid_is_rejected():
    k = load_trusted_keys([{"key_id": "a" * 8, "valid_from": _iso(T0 + timedelta(days=5))}])[0]
    s = key_status_at(k, T0, content_hash=H)
    assert s.state == "not_yet_valid" and s.signature_acceptable is False


def test_a_current_key_is_current():
    k = load_trusted_keys([{"key_id": "a" * 8}])[0]
    assert key_status_at(k, T0, content_hash=H).state == "current"


# ---------------------------------------------------------------------------
# verify_signed_object keeps the four claims apart
# ---------------------------------------------------------------------------
def _signed(payload, **over):
    import hashlib

    from vidimus.audit.canonical import canonicalize
    from vidimus.audit.keys import generate_keypair
    from vidimus.audit.signing import sign_hex

    kp = generate_keypair()
    pub = kp.public_key_hex
    digest = hashlib.sha256(canonicalize(payload)).hexdigest()
    obj = {
        "public_key": pub,
        "key_id": key_id_of(pub),
        "content_hash": digest,
        "signature": sign_hex(kp.private_key, digest.encode()),
        "issued_at": _iso(T0),
    }
    obj.update(over)
    return obj, pub


def test_a_valid_object_verifies_and_states_its_limits():
    payload = {"requirement": "R1", "verdict": "conformant"}
    obj, pub = _signed(payload)
    trusted = load_trusted_keys([{"key_id": obj["key_id"], "public_key": pub}])
    out = verify_signed_object(obj, payload, trusted)
    assert out["integrity"] is True and out["provenance"] is True
    assert out["findings"] == []
    joined = " ".join(out["does_not_attest"])
    assert "issued_at is written by the signer" in joined
    assert out["time_basis"] == "declared"
    assert any("DECLARED" in a for a in out["attests"])
    assert "factually correct" in joined
    assert "complete" in joined
    assert "run, tenant or specification" in joined


def test_a_mismatched_key_id_is_caught_before_anything_else():
    """A document naming one key and shipping another verifies against the one
    it ships."""
    payload = {"a": 1}
    obj, _ = _signed(payload, key_id="deadbeef")
    out = verify_signed_object(obj, payload, [])
    assert out["integrity"] is False
    assert "ships" in out["findings"][0]


def test_a_different_payload_fails_integrity():
    payload = {"a": 1}
    obj, pub = _signed(payload)
    trusted = load_trusted_keys([{"key_id": obj["key_id"], "public_key": pub}])
    out = verify_signed_object(obj, {"a": 2}, trusted)
    assert out["integrity"] is False
    assert any("content hash" in f for f in out["findings"])


def test_an_untrusted_key_fails_provenance_but_not_integrity():
    """Integrity and provenance are different questions and are reported
    separately."""
    payload = {"a": 1}
    obj, _ = _signed(payload)
    out = verify_signed_object(obj, payload, [])
    assert out["integrity"] is True
    assert out["provenance"] is False
    assert any("not in the trusted list" in f for f in out["findings"])


def test_a_malformed_object_is_reported_as_malformed():
    out = verify_signed_object({"key_id": "x"}, {}, [])
    assert out["integrity"] is False
    assert "malformed" in out["findings"][0]


# ---------------------------------------------------------------------------
# The proof cannot be forged or borrowed
# ---------------------------------------------------------------------------
def test_a_caller_cannot_construct_a_verified_proof():
    """verified=True supplied from outside is an assertion, and the signer
    already asserted the time with issued_at."""
    with pytest.raises(ValueError, match="cannot be constructed directly"):
        VerifiedTimeProof(source="rfc3161", proven_at=T0, covers_hash=H)


def test_an_unverified_claim_cannot_be_flipped_by_ordinary_assignment():
    """What frozenness actually buys, stated without overclaiming.

    This test replaces one asserting that a claim is "never verified whatever
    a caller does". That was not true, and the test passed for the wrong
    reason: `object.__setattr__` bypasses a frozen dataclass and DID set the
    flag, after which the assertion inside the `with` block raised
    AssertionError -- which `pytest.raises(Exception)` duly caught. The test
    was green because its own assertion failed.

    The real boundary is below, in three parts: the flag is False at birth,
    ordinary assignment raises, and `VerifiedTimeProof` cannot be built
    without the verifier's token. The bypass is asserted too, so that nobody
    reads frozenness as a guarantee it does not give.
    """
    p = _proof(T0)
    assert p.verified is False

    with pytest.raises(dataclasses.FrozenInstanceError):
        p.verified = True  # the ordinary way to try
    assert p.verified is False


def test_frozenness_does_not_stop_object_setattr():
    """A KNOWN LIMIT, asserted so it cannot be mistaken for a guarantee.

    No Python-level attribute protection survives `object.__setattr__`; it
    exists precisely to bypass `__setattr__`. So the design does not rest on
    frozenness: it rests on `VerifiedTimeProof` being constructible only
    through `_accept`, which an implementation has to call in its own code
    after checking the proof. Code running in this process can still forge the
    flag, and this project claims nothing stronger. The next test shows that
    forging the flag alone gains nothing.
    """
    p = _proof(T0)
    object.__setattr__(p, "verified", True)
    assert p.verified is True


def test_a_flag_flipped_by_object_setattr_is_not_evidence():
    """The flag can be overwritten, so nothing decides on it. It used to: a
    claim with the flag flipped restored a signature by a revoked key."""
    p = _proof(T0)
    object.__setattr__(p, "verified", True)
    key = load_trusted_keys(
        [
            {
                "key_id": "k",
                "revoked_at": _iso(T0 + timedelta(days=10)),
                "revocation_reason": "stolen",
            }
        ]
    )[0]
    assert not is_verified(p)
    assert p.to_dict()["verified"] is False
    st = key_status_at(key, T0, time_proof=p, content_hash=H)
    assert not st.signature_acceptable
    assert st.time_basis == "rfc3161:unverified"
    # The same claim, checked by a verifier, does count.
    assert key_status_at(key, T0, time_proof=_verified(T0), content_hash=H).signature_acceptable


def test_a_proof_must_name_the_content_it_covers():
    """Without it a genuine token for a DIFFERENT document is accepted here."""
    with pytest.raises(ValueError, match="must name the content hash"):
        TimeProof(source="rfc3161", proven_at=T0, covers_hash="")


def test_a_proof_for_another_document_is_refused():
    k = load_trusted_keys(
        [
            {
                "key_id": "a" * 8,
                "revoked_at": _iso(T0 + timedelta(days=10)),
                "revocation_reason": "stolen",
            }
        ]
    )[0]
    borrowed = _verified(T0 + timedelta(days=5), covers=OTHER_H)
    s = key_status_at(k, T0 + timedelta(days=5), content_hash=H, time_proof=borrowed)
    assert s.signature_acceptable is False
    assert "DIFFERENT document" in s.detail
    assert s.time_basis.endswith(":unbound")


def test_a_proof_without_a_content_hash_to_bind_to_is_refused():
    k = load_trusted_keys(
        [
            {
                "key_id": "a" * 8,
                "revoked_at": _iso(T0 + timedelta(days=10)),
                "revocation_reason": "stolen",
            }
        ]
    )[0]
    s = key_status_at(k, T0 + timedelta(days=5), time_proof=_verified(T0 + timedelta(days=5)))
    assert s.signature_acceptable is False
    assert "without the content hash to bind it to" in s.detail


def test_the_verifier_double_refuses_a_mismatched_hash():
    """Even the test double will not accept a proof for other content."""
    with pytest.raises(ValueError, match="does not cover this content"):
        _Verifier().verify(_proof(T0, covers=OTHER_H), H)
