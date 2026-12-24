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
    "MIN_TOKEN_LENGTH",
    "AuthConfigError",
    "ServiceConfig",
    "TokenPolicy",
    "build_envelope",
    "create_app",
    "load_token",
    "require_token",
    "service_info",
]


# 32 characters is `openssl rand -hex 32` halved -- 16 bytes of entropy. The
# Spec Conformance sidecar settled on this and it is the stricter of the two
# values in use, so it is the one promoted here.
MIN_TOKEN_LENGTH = 32


class AuthConfigError(RuntimeError):
    """The service is misconfigured for authentication. Raised at startup, not
    at request time: a service that starts and then rejects everything is
    harder to diagnose than one that refuses to start."""


def load_token(
    *,
    env_var: str = "VIDIMUS_AUTH_TOKEN",
    file_var: str = "VIDIMUS_AUTH_TOKEN_FILE",
    insecure_var: str = "VIDIMUS_ALLOW_INSECURE",
    fingerprint_log: Callable[[str], None] | None = None,
) -> tuple[str | None, str]:
    """Resolve the caller token. Returns (token, source); None disables auth.

    Order: the variable, then a file, then an explicit insecure escape hatch.
    The file form exists because a token in an environment variable is visible
    in `ps`, in a container inspect, and in any crash dump that captures the
    environment; a file can be mounted as a secret with its own permissions.

    Refuses to start when nothing is configured. Defaulting to open because a
    variable is unset turns a deployment mistake into a silent one -- here the
    stake is higher than usual, because an open service hands a signature from
    the production key to anyone who can reach it.

    Promoted from the Spec Conformance sidecar, which had the more complete
    implementation. vidimus.service had only the single-variable form.
    """
    import logging

    log = logging.getLogger(__name__)

    tok = os.environ.get(env_var)
    if tok:
        tok = tok.strip()
        if len(tok) < MIN_TOKEN_LENGTH:
            raise AuthConfigError(
                f"{env_var} is shorter than {MIN_TOKEN_LENGTH} characters. "
                f"Use at least 16 bytes of entropy, e.g. "
                f"`openssl rand -hex 32`."
            )
        return tok, f"env {env_var}"

    path = os.environ.get(file_var)
    if path:
        from pathlib import Path

        try:
            tok = Path(path).read_text().strip()
        except OSError:
            raise AuthConfigError(f"{file_var} is set but the file cannot be read") from None
        if len(tok) < MIN_TOKEN_LENGTH:
            raise AuthConfigError(
                f"the token in {file_var} is shorter than {MIN_TOKEN_LENGTH} characters"
            )
        return tok, f"file {path}"

    if os.environ.get(insecure_var) == "1":
        log.warning(
            "AUTHENTICATION DISABLED (%s=1). Every caller that can reach this "
            "service can obtain a signature from its signing key. Local "
            "development only.",
            insecure_var,
        )
        return None, f"disabled ({insecure_var}=1)"

    raise AuthConfigError(
        f"No caller token configured. Set {env_var} or {file_var}. Refusing "
        f"to start: without one, this service signs for anyone who can reach "
        f"it. For LOCAL DEVELOPMENT ONLY, set {insecure_var}=1."
    )


def check_token_length(token: str) -> None:
    """One minimum for every service of this library."""
    if len(token) < MIN_TOKEN_LENGTH:
        raise RuntimeError(
            f"caller token is shorter than {MIN_TOKEN_LENGTH} characters, hence guessable: "
            f"generate one with `openssl rand -hex 32`"
        )


def same_token(presented: str, expected: str) -> bool:
    """Constant-time comparison. Over bytes: compare_digest raises TypeError on
    a str that is not ASCII, which let a caller turn a refusal into a 500."""
    return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))


def token_fingerprint(token: str) -> str:
    """A short, non-reversible label for logs. Never the token itself."""
    import hashlib

    return hashlib.sha256(token.encode()).hexdigest()[:12]


class TokenPolicy:
    """Checks a presented Authorization header against the expected token.

    The status codes are deliberate and distinct:
      401 with WWW-Authenticate -- no credential, or a malformed one. The
          caller has not authenticated and the header tells it how.
      403 -- a well-formed credential that is wrong. The caller authenticated
          and is not allowed; answering 401 here would invite a client to
          retry the same bad token forever.

    Promoted from the sidecar, which drew this distinction; the library's
    earlier require_token answered 401 for both and sent no challenge header.
    """

    def __init__(self, token: str | None, source: str = "unknown"):
        self._token = token
        self.source = source
        self.enabled = token is not None
        if self.enabled:
            import logging

            logging.getLogger(__name__).warning(
                "caller authentication enabled: token=%s source=%s",
                token_fingerprint(token or ""),
                source,
            )

    @classmethod
    def from_env(cls, **kw: Any) -> TokenPolicy:
        tok, src = load_token(**kw)
        return cls(tok, src)

    def check(self, authorization: str | None) -> None:
        """Raise HTTPException unless the header carries the right token."""
        if not self.enabled:
            return
        from fastapi import HTTPException, status

        if not authorization:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="missing Authorization header",
                headers={"WWW-Authenticate": "Bearer"},
            )
        scheme, _, presented = authorization.partition(" ")
        if scheme.lower() != "bearer" or not presented:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authorization must be 'Bearer <token>'",
                headers={"WWW-Authenticate": "Bearer"},
            )
        # Constant time: a length-sensitive or early-exit comparison leaks the
        # token one byte at a time to a caller who can measure latency.
        if not same_token(presented.strip(), self._token or ""):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="invalid token")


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
                f"because that turns a deployment mistake into a silent one."
            )
        if self.resolved_token() is not None:
            check_token_length(self.resolved_token() or "")


def require_token(config: ServiceConfig) -> Callable[..., Any]:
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
            raise HTTPException(status_code=401, detail="missing bearer token")
        presented = authorization.split(" ", 1)[1].strip()
        if not same_token(presented, expected):
            raise HTTPException(status_code=401, detail="invalid token")

    return _check


def build_envelope(
    *,
    assessment: dict[str, Any],
    attests: Sequence[str],
    does_not_attest: Sequence[str],
    signature: dict[str, Any] | None = None,
    key_id: str | None = None,
    verified: bool | None = None,
) -> dict[str, Any]:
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
            "treat cryptographic integrity as a verdict on correctness."
        )
    env: dict[str, Any] = {
        "assessment": assessment,
        "integrity": {
            "signed": signature is not None,
            "key_id": key_id,
            "signature_verified": verified,
            "attests": list(attests),
            "does_not_attest": [
                *does_not_attest,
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


def service_info(config: ServiceConfig) -> dict[str, Any]:
    """What /health reports. The auth posture is visible on purpose."""
    from vidimus import __version__

    return {
        "service": config.title,
        "library_version": __version__,
        "authenticated": config.resolved_token() is not None,
        "open_by_configuration": config.resolved_token() is None,
        "note": (
            "this service accepts unauthenticated calls because it was "
            "started with allow_unauthenticated=True"
            if config.resolved_token() is None
            else "callers must present a bearer token"
        ),
    }


def create_app(config: ServiceConfig | None = None, *, include_default_routes: bool = True) -> Any:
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
            "pip install 'vidimus-audit[otel]'. It is deliberately not a core "
            "dependency, so that importing vidimus does not pull a web "
            "framework into a library consumer."
        ) from e

    from vidimus import __version__

    app = FastAPI(title=config.title, version=config.version or __version__)
    checker = require_token(config)

    def _auth(authorization: str | None = Header(default=None)) -> None:
        checker(authorization)

    app.state.vidimus_config = config
    app.state.vidimus_auth = Depends(_auth)

    if include_default_routes:

        @app.get("/health")
        def health() -> dict[str, Any]:  # pragma: no cover - trivial
            return service_info(config)

        @app.get("/capabilities")
        def capabilities() -> dict[str, Any]:  # pragma: no cover - trivial
            return {
                "envelope": "integrity and assessment are separate fields",
                "signing": "Ed25519 over RFC 8785-style canonical JSON",
                "identity": (
                    "not established by a signature alone; bind keys through an external anchor"
                ),
                "private_keys": "never served by any route",
            }

    return app
