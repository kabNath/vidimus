"""Key trust: expiry and revocation are different events.

The tests assert the distinction, because collapsing it is the defect: one
mechanism for both either disowns correct historical records or rewrites the
window silently.
"""

from datetime import datetime, timedelta, timezone

import pytest

from vidimus.audit.trust import (TimeProof, TrustedKey, TrustedKeysError,
                                key_id_of, key_status_at, load_trusted_keys,
                                parse_time, verify_signed_object)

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
        load_trusted_keys([{"key_id": "a" * 8,
                            "valid_from": _iso(T0),
                            "valid_until": _iso(T0 - timedelta(days=1))}])


def test_revocation_without_a_reason_is_refused():
    """A revocation with no recorded reason cannot be audited, and cannot be
    told apart from an expiry entered in the wrong field."""
    with pytest.raises(TrustedKeysError, match="no revocation_reason"):
        load_trusted_keys([{"key_id": "a" * 8, "revoked_at": _iso(T0)}])


def test_compromise_after_revocation_is_refused():
    with pytest.raises(TrustedKeysError, match="compromise began after"):
        load_trusted_keys([{"key_id": "a" * 8,
                            "revoked_at": _iso(T0),
                            "compromised_from": _iso(T0 + timedelta(days=1)),
                            "revocation_reason": "test"}])


# ---------------------------------------------------------------------------
# The distinction itself
# ---------------------------------------------------------------------------
def test_a_signature_made_before_expiry_stays_valid_forever():
    """Expiry is scheduled end-of-life. Removing the key instead would
    invalidate everything it ever signed."""
    k = load_trusted_keys([{"key_id": "a" * 8, "valid_from": _iso(T0),
                            "valid_until": _iso(T0 + timedelta(days=30))}])[0]
    s = key_status_at(k, T0 + timedelta(days=10))
    assert s.state == "expired"
    assert s.signature_acceptable is True
    assert "stays valid" in s.detail


def test_a_signature_made_after_expiry_is_not_accepted():
    k = load_trusted_keys([{"key_id": "a" * 8,
                            "valid_until": _iso(T0 + timedelta(days=30))}])[0]
    s = key_status_at(k, T0 + timedelta(days=31))
    assert s.state == "expired" and s.signature_acceptable is False


def test_a_declared_date_alone_does_not_beat_a_revocation():
    """THE FORGERY WINDOW. issued_at is a field the signer wrote inside the
    payload the signer signed, so a holder of the stolen key sets it to any
    value. Accepting a declared pre-revocation date would let anyone with the
    key backdate their way past the revocation."""
    k = load_trusted_keys([{"key_id": "a" * 8,
                            "revoked_at": _iso(T0 + timedelta(days=10)),
                            "revocation_reason": "laptop stolen"}])[0]
    before = key_status_at(k, T0 + timedelta(days=5))
    assert before.signature_acceptable is False
    assert before.time_basis == "declared"
    assert "no time proof was supplied" in before.detail
    assert "backdated forgeries" in before.detail

    after = key_status_at(k, T0 + timedelta(days=11))
    assert after.state == "revoked" and after.signature_acceptable is False


def test_a_verified_time_proof_restores_the_pre_revocation_signature():
    k = load_trusted_keys([{"key_id": "a" * 8,
                            "revoked_at": _iso(T0 + timedelta(days=10)),
                            "revocation_reason": "laptop stolen"}])[0]
    proof = TimeProof("rfc3161", T0 + timedelta(days=5), "token-1", verified=True)
    s = key_status_at(k, T0 + timedelta(days=5), time_proof=proof)
    assert s.signature_acceptable is True
    assert s.time_basis == "rfc3161:verified"
    assert "independently established" in s.detail


def test_an_unverified_proof_is_not_a_proof():
    """A proof that is merely present is not a proof this verifier checked."""
    k = load_trusted_keys([{"key_id": "a" * 8,
                            "revoked_at": _iso(T0 + timedelta(days=10)),
                            "revocation_reason": "stolen"}])[0]
    proof = TimeProof("rfc3161", T0 + timedelta(days=5), "token", verified=False)
    s = key_status_at(k, T0 + timedelta(days=5), time_proof=proof)
    assert s.signature_acceptable is False
    assert "was not verified by this verifier" in s.detail


def test_a_proof_that_places_the_document_after_the_cutoff_is_refused():
    """The proof is evidence, not an exemption: it can also contradict the
    declared date."""
    k = load_trusted_keys([{"key_id": "a" * 8,
                            "revoked_at": _iso(T0 + timedelta(days=10)),
                            "revocation_reason": "stolen"}])[0]
    proof = TimeProof("transparency", T0 + timedelta(days=20), "idx-9",
                      verified=True)
    s = key_status_at(k, T0 + timedelta(days=5), time_proof=proof)
    assert s.signature_acceptable is False
    assert "at or after the revocation cutoff" in s.detail


def test_no_timestamp_verifier_ships_and_the_stub_refuses_loudly():
    """A stub returning True would make a verifier believe it had checked."""
    from vidimus.audit.trust import TimestampVerifier
    with pytest.raises(NotImplementedError, match="believe it had checked"):
        TimestampVerifier().verify(
            TimeProof("rfc3161", T0, "t"), "deadbeef")


def test_expiry_needs_no_proof_because_no_adversary_benefits():
    """A declared date before expiry is accepted: the key was never
    compromised, so nobody gains from lying about it."""
    k = load_trusted_keys([{"key_id": "a" * 8,
                            "valid_until": _iso(T0 + timedelta(days=30))}])[0]
    s = key_status_at(k, T0 + timedelta(days=10))
    assert s.signature_acceptable is True
    assert "no adversary who benefits" in s.detail


def test_a_compromise_believed_to_predate_discovery_moves_the_cutoff_back():
    """Taking the later date would accept signatures made with a key already in
    someone else's hands."""
    k = load_trusted_keys([{"key_id": "a" * 8,
                            "revoked_at": _iso(T0 + timedelta(days=20)),
                            "compromised_from": _iso(T0 + timedelta(days=5)),
                            "revocation_reason": "credential found in a log"}])[0]

    # Day 4 is before the earlier cutoff, so it CAN stand -- but only with a
    # verified proof. A declared date alone is refused, like any other
    # pre-revocation claim.
    declared = key_status_at(k, T0 + timedelta(days=4))
    assert declared.signature_acceptable is False
    assert "no time proof" in declared.detail

    proven = key_status_at(k, T0 + timedelta(days=4),
                           time_proof=TimeProof("anchor", T0 + timedelta(days=4),
                                                "tx-1", verified=True))
    assert proven.signature_acceptable is True

    # Day 10 is after compromised_from, so even a verified proof refuses it:
    # the cutoff is the EARLIER of the two dates.
    mid = key_status_at(k, T0 + timedelta(days=10),
                        time_proof=TimeProof("anchor", T0 + timedelta(days=10),
                                             "tx-2", verified=True))
    assert mid.signature_acceptable is False
    assert "compromised_from" in mid.detail


def test_a_key_not_yet_valid_is_rejected():
    k = load_trusted_keys([{"key_id": "a" * 8,
                            "valid_from": _iso(T0 + timedelta(days=5))}])[0]
    s = key_status_at(k, T0)
    assert s.state == "not_yet_valid" and s.signature_acceptable is False


def test_a_current_key_is_current():
    k = load_trusted_keys([{"key_id": "a" * 8}])[0]
    assert key_status_at(k, T0).state == "current"


# ---------------------------------------------------------------------------
# verify_signed_object keeps the four claims apart
# ---------------------------------------------------------------------------
def _signed(payload, **over):
    from vidimus.audit.canonical import canonicalize
    from vidimus.audit.keys import generate_keypair
    from vidimus.audit.signing import sign_hex
    import hashlib
    kp = generate_keypair()
    pub = kp.public_key_hex
    digest = hashlib.sha256(canonicalize(payload)).hexdigest()
    obj = {"public_key": pub, "key_id": key_id_of(pub),
           "content_hash": digest,
           "signature": sign_hex(kp.private_key, digest.encode()),
           "issued_at": _iso(T0)}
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
