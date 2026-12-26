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
from vidimus.audit.trust import (
    KeyStatus,
    TimeProof,
    TimestampVerifier,
    TrustedKey,
    TrustedKeysError,
    VerifiedTimeProof,
    key_status_at,
    load_trusted_keys,
    verify_signed_object,
)
from vidimus.audit.trust import key_id_of as key_id_of
from vidimus.audit.trust import parse_time as parse_time

__all__ = [
    "Attestation",
    "CalibratedMetric",
    "KeyStatus",
    "OnchainAnchor",
    "Span",
    "TimeProof",
    "TimestampVerifier",
    "Trace",
    "TrustedKey",
    "TrustedKeysError",
    "VerifiedTimeProof",
    "attest",
    "audit",
    "key_status_at",
    "load_trusted_keys",
    "trace",
    "verify",
    "verify_signed_object",
]
