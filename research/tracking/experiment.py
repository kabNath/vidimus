"""B9: experiment tracking, reproducibility and Vidimus attestation.

What this gives an Axis-B run
-----------------------------
* **Independent random streams.** One master seed, named sub-streams derived
  with `numpy.random.SeedSequence`. Adapted from `camoe/seeding.py` in the
  author's CAMoE repository, whose docstring records why it exists: an
  earlier protocol used the run seed for two different streams, so the
  control's noise was correlated with batch order. A control whose noise is
  correlated with the batch order is not a control.

* **A config hash computed over canonical JSON**, so two runs can be compared
  for identity rather than by reading them side by side.

* **An append-only metric log** (JSONL), flushed per record, so a run that
  dies still has everything up to the failure.

* **An Ed25519-signed record** of config, dataset digest, code digest,
  environment and final metrics, verifiable with the same Vidimus primitives
  the conformance product uses -- and with the same separation of claims:
  the signature proves the record was not altered after the fact. It says
  nothing about whether the experiment was well designed or its conclusion
  correct.

A run is attested, not validated. Those are different words here on purpose.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from vidimus.audit.canonical import canonicalize
from vidimus.audit.keys import KeyPair, public_key_from_hex
from vidimus.audit.signing import sign_hex, verify_hex

#: Named random streams. Adding a name is safe; renaming or reordering is NOT,
#: because the position is hashed into the derivation. Never reuse a name for
#: a new purpose.
STREAMS: tuple[str, ...] = (
    "data",          # corpus shuffling, split assignment
    "init",          # parameter initialisation
    "training",      # batch order
    "dropout",       # stochastic regularisation
    "eval",          # evaluation-time sampling
    "augmentation",  # any input perturbation
)


def substream(master_seed: int, name: str) -> int:
    """A deterministic 32-bit sub-seed for `name`, independent of the others."""
    if name not in STREAMS:
        raise ValueError(f"unknown stream {name!r}; declare it in STREAMS first")
    ss = np.random.SeedSequence(entropy=int(master_seed),
                                spawn_key=(STREAMS.index(name) + 1,))
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def all_substreams(master_seed: int) -> dict[str, int]:
    return {n: substream(master_seed, n) for n in STREAMS}


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(paths: Iterable[Path]) -> str:
    """Digest over (relative name, content hash) pairs, order-independent."""
    entries = sorted((p.name, file_digest(p)) for p in paths if p.is_file())
    return sha256_hex(canonicalize([[n, h] for n, h in entries]))


def git_state(repo: Path | None = None) -> dict[str, Any]:
    """Commit and cleanliness of the working tree, when git is available."""
    repo = repo or Path.cwd()
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(["git", "-C", str(repo), *args],
                                  capture_output=True, text=True, timeout=10,
                                  check=True).stdout.strip()
        except Exception:
            return None
    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
        "dirty_files": None if not status else len(status.splitlines()),
    }


def environment() -> dict[str, Any]:
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "hostname_sha256": sha256_hex(platform.node()),  # identifies, not names
    }
    try:  # optional: absent on a CPU-only analysis box
        import torch  # type: ignore
        env["torch"] = torch.__version__
        env["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["device_name"] = torch.cuda.get_device_properties(0).name
    except Exception:
        env["torch"] = None
    return env


@dataclass
class RunConfig:
    """Everything that defines the experiment. Hashed canonically."""
    name: str
    master_seed: int
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def digest(self) -> str:
        return sha256_hex(canonicalize({"name": self.name,
                                        "master_seed": self.master_seed,
                                        "params": self.params}))


@dataclass
class ExperimentRecord:
    schema: str
    run_id: str
    config: dict
    config_sha256: str
    seeds: dict[str, int]
    dataset_digest: str | None
    code_digest: str | None
    git: dict
    environment: dict
    metrics: dict
    artifacts: dict[str, str]
    started_at: str
    completed_at: str | None
    status: str
    key_id: str | None = None
    issued_at: str | None = None
    content_hash: str | None = None
    signature: str | None = None
    public_key: str | None = None

    def signable(self) -> dict:
        d = asdict(self)
        for k in ("content_hash", "signature", "public_key"):
            d.pop(k)
        return d


class ExperimentRun:
    """Context manager wrapping one experiment.

        with ExperimentRun(cfg, Path("runs")) as run:
            run.log(step=1, loss=4.2)
            run.artifact("checkpoint", ckpt_path)
        record = run.attest(keypair)
    """

    SCHEMA = "project1.experiment-record.v1"

    def __init__(self, config: RunConfig, root: Path, *,
                 dataset_digest: str | None = None,
                 code_paths: Sequence[Path] | None = None,
                 repo: Path | None = None):
        self.config = config
        self.seeds = all_substreams(config.master_seed)
        self.dataset_digest = dataset_digest
        self.code_digest = tree_digest(code_paths) if code_paths else None
        self.git = git_state(repo)
        self.env = environment()
        self.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.completed_at: str | None = None
        self.status = "running"
        self.metrics: dict[str, Any] = {}
        self.artifacts: dict[str, str] = {}
        self._t0 = time.perf_counter()

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{stamp}_{config.name}_{config.digest[:8]}"
        self.dir = root / self.run_id
        n = 1
        while self.dir.exists():
            n += 1
            self.dir = root / f"{self.run_id}_{n}"
        self.dir.mkdir(parents=True)
        self._log = (self.dir / "metrics.jsonl").open("a", encoding="utf-8")
        (self.dir / "config.json").write_text(json.dumps(
            {"config": asdict(config), "config_sha256": config.digest,
             "seeds": self.seeds}, indent=2))

    # -- recording ---------------------------------------------------------
    def log(self, **fields: Any) -> None:
        """Append one metric record. Flushed immediately: a crashed run keeps
        everything up to the failure."""
        rec = {"t": round(time.perf_counter() - self._t0, 4), **fields}
        self._log.write(json.dumps(rec) + "\n")
        self._log.flush()

    def summary(self, **fields: Any) -> None:
        self.metrics.update(fields)

    def artifact(self, name: str, path: Path) -> str:
        """Record an output file by content hash."""
        d = file_digest(path)
        self.artifacts[name] = d
        return d

    def seed(self, stream: str) -> int:
        return self.seeds[stream]

    # -- lifecycle ---------------------------------------------------------
    def __enter__(self) -> "ExperimentRun":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.completed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.status = "complete" if exc_type is None else f"failed: {exc_type.__name__}"
        self._log.close()
        (self.dir / "record.json").write_text(json.dumps(self.record_dict(), indent=2))
        return False  # never swallow the exception

    def record_dict(self) -> dict:
        return asdict(ExperimentRecord(
            schema=self.SCHEMA, run_id=self.run_id,
            config=asdict(self.config), config_sha256=self.config.digest,
            seeds=self.seeds, dataset_digest=self.dataset_digest,
            code_digest=self.code_digest, git=self.git, environment=self.env,
            metrics=self.metrics, artifacts=self.artifacts,
            started_at=self.started_at, completed_at=self.completed_at,
            status=self.status,
        ))

    # -- attestation -------------------------------------------------------
    def attest(self, keypair: KeyPair, *, issued_at: str | None = None) -> dict:
        """Sign the record and write it beside the run. Returns the signed dict."""
        d = self.record_dict()
        d["key_id"] = keypair.fingerprint
        d["issued_at"] = issued_at or datetime.now(timezone.utc).isoformat(
            timespec="seconds").replace("+00:00", "Z")
        signable = {k: v for k, v in d.items()
                    if k not in ("content_hash", "signature", "public_key")}
        d["content_hash"] = sha256_hex(canonicalize(signable))
        d["signature"] = sign_hex(keypair.private_key, d["content_hash"].encode())
        d["public_key"] = keypair.public_key_hex
        (self.dir / "record.signed.json").write_text(json.dumps(d, indent=2))
        return d


def verify_record(record: dict) -> tuple[bool, list[str]]:
    """Integrity of a signed experiment record.

    Proves the record was not altered after signing. It does NOT establish
    that the experiment was sound, that the code did what the config says, or
    that the conclusion follows. Those are review questions.
    """
    issues: list[str] = []
    for f in ("content_hash", "signature", "public_key", "key_id"):
        if not record.get(f):
            issues.append(f"record is not signed: missing {f}")
    if issues:
        return False, issues
    signable = {k: v for k, v in record.items()
                if k not in ("content_hash", "signature", "public_key")}
    if sha256_hex(canonicalize(signable)) != record["content_hash"]:
        issues.append("content_hash does not match the record body")
    try:
        pub = public_key_from_hex(record["public_key"])
        if not verify_hex(pub, record["signature"], record["content_hash"].encode()):
            issues.append("Ed25519 signature does not verify")
    except Exception as exc:
        issues.append(f"public key unusable: {type(exc).__name__}")
    if sha256_hex(bytes.fromhex(record["public_key"])) != record["key_id"]:
        issues.append("key_id is not the fingerprint of public_key")
    return not issues, issues


def compare_runs(a: dict, b: dict) -> dict:
    """What differs between two runs, for reproducibility checks."""
    fields = ("config_sha256", "dataset_digest", "code_digest", "seeds")
    diffs = {f: (a.get(f), b.get(f)) for f in fields if a.get(f) != b.get(f)}
    git_a, git_b = a.get("git", {}), b.get("git", {})
    if git_a.get("commit") != git_b.get("commit"):
        diffs["git_commit"] = (git_a.get("commit"), git_b.get("commit"))
    return {
        "identical_inputs": not diffs,
        "differences": diffs,
        "note": ("Identical inputs make the runs comparable. They do not "
                 "guarantee identical outputs: GPU kernel selection and "
                 "non-deterministic reductions can still differ."),
    }
