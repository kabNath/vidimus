"""A6 -- the service surface, as a factory the sidecar consumes.

`spec-conformance-agentic/vidimus-svc/main.py` already implements eleven
routes and bearer auth against this library. This module does NOT reimplement
them. It is the reusable half: the app factory, the auth dependency, and the
response envelope that keeps cryptographic integrity separate from factual
correctness. The sidecar becomes a thin wrapper, so the two cannot drift
apart -- two copies of a signing path is how a key ends up handled two
different ways.

THE ENVELOPE IS THE POINT. Every response that carries a signature also
carries `integrity` and `assessment` as separate fields:

  integrity   what the cryptography establishes: this document is unmodified
              since it was signed, under the key named in it.
  assessment  what the system concluded, with its uncertainty.

These answer different questions and a caller that reads one as the other
draws a false conclusion. A verdict that "the implementation conforms" is
signed evidence that THIS CONCLUSION WAS REACHED, never evidence that the
conclusion is right. `build_envelope` writes both and refuses to emit a
signature field without an explicit `attests`/`does_not_attest` pair.

AUTH IS NOT OPTIONAL BY DEFAULT. `create_app()` requires a caller token
unless `allow_unauthenticated=True` is passed explicitly, and that flag is
recorded in /health so an operator can see that a service is open. A service
that silently started without auth because an environment variable was unset
is the failure mode this avoids.

FastAPI and uvicorn are in the `otel` extra, not the core dependencies. The
import is deferred so that `import vidimus` does not require them.
"""

from __future__ import annotations

import hmac
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ServiceConfig",
    "build_envelope",
    "create_app",
    "require_token",
    "service_info",
]


@dataclass(frozen=True)
class ServiceConfig:
    """How the service is allowed to run.

    allow_unauthenticated must be set deliberately. The default refuses to
    start without a token, because the alternative -- defaulting to open when
    the variable is missing -- turns a deployment mistake into a silent one.
    """
    token: str | None = None
    allow_unauthenticated: bool = False
    token_env: str = "VIDIMUS_SERVICE_TOKEN"
    title: str = "vidimus-service"
    version: str = ""
    extra_routers: tuple[Any, ...] = ()

    def resolved_token(self) -> str | None:
        return self.token or os.environ.get(self.token_env) or None

    def validate(self) -> None:
        if self.resolved_token() is None and not self.allow_unauthenticated:
            raise RuntimeError(
                f"no caller token: set {self.token_env} or pass token=. To run "
                f"an open service, pass allow_unauthenticated=True "
                f"explicitly -- it is never inferred from a missing variable, "
                f"because that turns a deployment mistake into a silent one.")
        if self.resolved_token() is not None and len(self.resolved_token() or "") < 16:
            raise RuntimeError(
                "caller token is shorter than 16 characters; a token that "
                "short is guessable at service rates")


def require_token(config: ServiceConfig) -> Callable:
    """A dependency that checks the bearer token in constant time.

    hmac.compare_digest, not ==: a byte-by-byte comparison leaks the token's
    prefix through timing, and a service that answers thousands of requests
    makes that measurable.
    """
    expected = config.resolved_token()

    def _check(authorization: str | None = None) -> None:
        if expected is None:
            return  # open by explicit configuration; recorded in /health
        from fastapi import HTTPException
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401,
                                detail="missing bearer token")
        presented = authorization.split(" ", 1)[1].strip()
        if not hmac.compare_digest(presented, expected):
            raise HTTPException(status_code=401, detail="invalid token")

    return _check


def build_envelope(*, assessment: dict, attests: Sequence[str],
                   does_not_attest: Sequence[str],
                   signature: dict | None = None,
                   key_id: str | None = None,
                   verified: bool | None = None) -> dict:
    """The response envelope: integrity and assessment, never merged.

    A signature proves that a document is unmodified under the key named in
    it. It proves nothing about whether the assessment inside is correct, and
    it does not by itself establish WHOSE key that is -- identity needs an
    external anchor such as trusted-keys.json. Both limits are stated in the
    envelope rather than left to the caller's assumption.
    """
    if signature is not None and not (attests and does_not_attest):
        raise ValueError(
            "a signed response must state both what it attests and what it "
            "does not. A signature with no stated scope invites the reader to "
            "treat cryptographic integrity as a verdict on correctness.")
    env: dict[str, Any] = {
        "assessment": assessment,
        "integrity": {
            "signed": signature is not None,
            "key_id": key_id,
            "signature_verified": verified,
            "attests": list(attests),
            "does_not_attest": list(does_not_attest) + [
                "that the assessment above is factually correct",
                "whose key this is: the signature verifies under the key "
                "embedded in the document; binding that key to an identity "
                "requires an external anchor",
            ],
        },
        "issued_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if signature is not None:
        env["signature"] = signature
    return env


def service_info(config: ServiceConfig) -> dict:
    """What /health reports. The auth posture is visible on purpose."""
    from vidimus import __version__
    return {
        "service": config.title,
        "library_version": __version__,
        "authenticated": config.resolved_token() is not None,
        "open_by_configuration": config.resolved_token() is None,
        "note": ("this service accepts unauthenticated calls because it was "
                 "started with allow_unauthenticated=True"
                 if config.resolved_token() is None else
                 "callers must present a bearer token"),
    }


def create_app(config: ServiceConfig | None = None, *,
               include_default_routes: bool = True):
    """Build the FastAPI application.

    The sidecar calls this and registers its own routes on the returned app,
    so the auth dependency, the envelope and the health posture live in one
    place. Nothing here loads or returns a private key: key handling stays in
    vidimus.audit.keys, and no route may serve a private key.
    """
    config = config or ServiceConfig()
    config.validate()

    try:
        from fastapi import Depends, FastAPI, Header
    except ImportError as e:  # pragma: no cover - exercised by the extras test
        raise RuntimeError(
            "vidimus.service needs FastAPI, which is in the 'otel' extra: "
            "pip install 'vidimus[otel]'. It is deliberately not a core "
            "dependency, so that importing vidimus does not pull a web "
            "framework into a library consumer.") from e

    from vidimus import __version__

    app = FastAPI(title=config.title,
                  version=config.version or __version__)
    checker = require_token(config)

    def _auth(authorization: str | None = Header(default=None)) -> None:
        checker(authorization)

    app.state.vidimus_config = config
    app.state.vidimus_auth = Depends(_auth)

    if include_default_routes:
        @app.get("/health")
        def health() -> dict:  # pragma: no cover - trivial
            return service_info(config)

        @app.get("/capabilities")
        def capabilities() -> dict:  # pragma: no cover - trivial
            return {
                "envelope": "integrity and assessment are separate fields",
                "signing": "Ed25519 over RFC 8785 canonical JSON",
                "identity": ("not established by a signature alone; bind keys "
                             "through an external anchor"),
                "private_keys": "never served by any route",
            }

    return app
