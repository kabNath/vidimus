"""B9: bind real training artefacts to a signed Vidimus experiment record.

What a signed record establishes, and what it does not
------------------------------------------------------
This is the distinction the whole trust layer rests on, so it is stated in the
record itself and not only here.

A signed record establishes **integrity and provenance**: that these weights,
this metrics log and this corpus are the artefacts the run produced, that the
configuration and code were what the record says, and that nothing has been
altered since signing. Anyone with the public key can check it.

It establishes **nothing whatever about whether the model is any good**. A run
that diverged, trained on the wrong corpus, or learned nothing at all signs
exactly as cleanly as one that worked. A valid signature over a loss of 10.8 is
a valid signature over a model that learned nothing.

So the record carries `attests` and `does_not_attest` as explicit fields, and
`SIGNATURE_SCOPE` is quoted into every one. The failure this guards against is
a reader -- a future us, a reviewer, a release page -- seeing "signed,
verified" and reading it as "validated".

Nor does a record mean the run finished. `status` is set from how the run
actually ended; a record whose status is "failed" or "running" is still a valid
signed record of an unfinished run, and `completeness` says which.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from vidimus.audit.keys import KeyPair

from research.tracking.experiment import (ExperimentRun, RunConfig,
                                          file_digest, sha256_hex,
                                          verify_record)

SIGNATURE_SCOPE = {
    "attests": [
        "the artefact digests: these weights, metrics and corpus are what the "
        "run produced and are unaltered since signing",
        "the configuration, code tree digest and git state recorded here",
        "the execution backend, including whether deterministic algorithms "
        "were in force",
        "the seeds, as named substreams of the master seed",
    ],
    "does_not_attest": [
        "that the model is correct, useful, or better than any other model",
        "that the reported losses indicate learning rather than divergence",
        "that the corpus is appropriately licensed for any particular use",
        "that the run completed; see `status` and `completeness`",
        "that results are reproducible on other hardware, drivers or library "
        "versions",
    ],
}


@contextmanager
def attested_pretraining_run(
    *,
    name: str,
    master_seed: int,
    config_params: dict[str, Any],
    root: Path,
    corpus_manifest: Path | None = None,
    code_paths: list[Path] | None = None,
    repo: Path | None = None,
):
    """Wrap a training run so its artefacts land in a signed record.

    The corpus manifest is digested as the dataset identity. The weights are
    recorded by content hash rather than copied: a 500 MB checkpoint beside a
    1 KB record helps nobody, and the hash is what a verifier needs.
    """
    dataset_digest = file_digest(corpus_manifest) if corpus_manifest else None
    cfg = RunConfig(name=name, master_seed=master_seed, params=config_params)
    run = ExperimentRun(cfg, root, dataset_digest=dataset_digest,
                        code_paths=code_paths, repo=repo)
    with run:
        yield run


def finalise(run: ExperimentRun, keypair: KeyPair, *,
             checkpoint: Path | None = None,
             metrics_log: Path | None = None,
             corpus_manifest: Path | None = None,
             final_metrics: dict[str, Any] | None = None,
             backend: dict[str, Any] | None = None) -> dict:
    """Record the artefacts, attach the scope statement, and sign.

    Every artefact is recorded by digest of the file as it is on disk now, so
    a checkpoint written after this call is not the one attested.
    """
    for label, path in (("checkpoint", checkpoint),
                        ("metrics_log", metrics_log),
                        ("corpus_manifest", corpus_manifest)):
        if path is not None:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(
                    f"{label} {p} does not exist; a record naming an artefact "
                    f"that is not there would attest to nothing")
            run.artifact(label, p)

    # Signing inside the `with` block would stamp every record "running",
    # because the context manager sets the final status on exit. That is not a
    # cosmetic problem: a record whose status always says "running" trains the
    # reader to ignore the field, and the one time a run really did die early
    # nobody would notice. Refuse, and say what to do instead.
    if run.status == "running":
        raise RuntimeError(
            "finalise() was called while the run is still open, so its status "
            "would be recorded as 'running' whatever actually happened. Call "
            "finalise() after the `with attested_pretraining_run(...)` block "
            "has exited, using the same run object.")

    summary: dict[str, Any] = dict(final_metrics or {})
    summary["signature_scope"] = SIGNATURE_SCOPE
    if backend is not None:
        summary["backend"] = backend
        summary["deterministic"] = bool(backend.get("deterministic_algorithms"))
    # Completeness is derived from the run, never asserted by the caller: a
    # caller that could set it would be able to sign "complete" over a run that
    # stopped early.
    summary["completeness"] = (
        "ran to the configured step count" if run.status == "complete"
        else f"run status: {run.status} -- this record attests to an "
             f"unfinished run")
    run.summary(**summary)
    return run.attest(keypair)


def verify_artefacts(record: dict, *, base: Path) -> tuple[bool, list[str]]:
    """Check the signature AND that each named artefact still hashes to its
    recorded digest.

    `verify_record` alone proves the record is internally intact and correctly
    signed; it cannot know whether the files it names still match. A record
    that verifies while its checkpoint has been replaced is exactly the failure
    an attestation is supposed to prevent, so both halves are checked here and
    the result says which half failed.
    """
    ok, problems = verify_record(record)
    problems = list(problems)
    artefacts = record.get("artifacts") or {}
    if not artefacts:
        problems.append("record names no artefacts")
        ok = False
    for label, digest in artefacts.items():
        candidate = Path(base) / label
        matches = [p for p in Path(base).rglob("*")
                   if p.is_file() and file_digest(p) == digest]
        if matches:
            continue
        problems.append(
            f"artefact {label!r}: no file under {base} hashes to {digest[:16]}..."
            f" (it may have been replaced, moved or never written)")
        ok = False
    return ok, problems
