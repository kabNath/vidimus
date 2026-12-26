"""Vidimus — The trust layer for agentic AI.

Tamper-evident traces, calibrated uncertainty, cryptographic attestations.

Quick start:
    >>> import vidimus
    >>> vidimus.init(workspace="my-workspace")
    >>> @vidimus.audit
    ... def my_agent(query: str) -> str:
    ...     return f"echo: {query}"

For full documentation, see https://github.com/kabNath/vidimus#readme
"""

from typing import Any

from vidimus._version import __version__
from vidimus.audit.attest import attest, verify
from vidimus.audit.decorator import audit, trace
from vidimus.audit.schemas import (
    Attestation,
    CalibratedMetric,
    Span,
    Trace,
)
from vidimus.config import init

__all__ = [
    "Attestation",
    "CalibratedMetric",
    "Span",
    "Trace",
    "__version__",
    "attest",
    "audit",
    "calibrate",
    "compare_metrics",
    "init",
    "trace",
    "verify",
]


def __getattr__(name: str) -> Any:
    """A6's surfaces, imported on demand.

    vidimus.metrics pulls numpy (already a core dependency) and
    vidimus.service pulls FastAPI (deliberately not one), so neither is
    imported at package load: a library consumer that never calls them should
    not pay for them, and `import vidimus` must not require a web framework.
    """
    if name == "calibrate":
        from vidimus.metrics import calibrate

        return calibrate
    if name == "compare_metrics":
        from vidimus.metrics import compare_many

        return compare_many
    if name in ("metrics", "service", "observability", "optimize", "federate", "neurosym"):
        import importlib

        return importlib.import_module(f"vidimus.{name}")
    raise AttributeError(f"module 'vidimus' has no attribute {name!r}")
