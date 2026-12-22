"""Module A — vidimus.audit.

Tamper-evident traces, calibrated uncertainty, cryptographic attestations.
"""

from vidimus.audit.attest import attest, verify
from vidimus.audit.decorator import audit, trace
from vidimus.audit.schemas import (
    Attestation,
    CalibratedMetric,
    OnchainAnchor,
    Span,
    Trace,
)
from vidimus.audit.trust import (KeyStatus, TimeProof, TimestampVerifier,
                                 TrustedKey, TrustedKeysError,
                                 VerifiedTimeProof, key_id_of, key_status_at,
                                 load_trusted_keys, parse_time,
                                 verify_signed_object)

__all__ = [
    "Attestation",
    "KeyStatus",
    "TimeProof",
    "TimestampVerifier",
    "VerifiedTimeProof",
    "TrustedKey",
    "TrustedKeysError",
    "key_status_at",
    "load_trusted_keys",
    "verify_signed_object",
    "CalibratedMetric",
    "OnchainAnchor",
    "Span",
    "Trace",
    "attest",
    "audit",
    "trace",
    "verify",
]
