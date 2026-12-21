"""B9: a signed record of a real training run, and the limits of what it says.

The failure these tests exist for is not a broken signature. It is a correct
signature read as a quality claim -- "signed and verified" taken to mean
"validated". A run that learned nothing signs exactly as cleanly as one that
worked, so the tests below pin the scope statement into the record and check
that a deliberately useless run still produces a valid signature.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs torch")
import torch.nn as nn  # noqa: E402

from vidimus.audit.keys import generate_keypair  # noqa: E402

from research.pretrain.attest import (SIGNATURE_SCOPE, attested_pretraining_run,  # noqa: E402
                                      finalise, verify_artefacts)
from research.pretrain.trainer import (TokenStream, TrainState,  # noqa: E402
                                       save_checkpoint, train)
from research.tracking.experiment import verify_record  # noqa: E402

CONTEXT, VOCAB = 16, 64


@pytest.fixture
def corpus(tmp_path):
    arr = (np.arange(CONTEXT * 120 + 1, dtype=np.uint16) % VOCAB)
    tokens = tmp_path / "tokens.bin"
    arr.tofile(tokens)
    manifest = tmp_path / "corpus.manifest.json"
    manifest.write_text(json.dumps({
        "documents": 12, "tokens": int(arr.size),
        "licence": "CC0-1.0", "source": "synthetic fixture",
    }, indent=2))
    return tokens, manifest


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 32)
        self.head = nn.Linear(32, VOCAB, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, x):
        return self.head(torch.tanh(self.emb(x)))


@pytest.fixture
def signed(tmp_path, corpus):
    """A short but genuine run: train, checkpoint, record, sign."""
    tokens, manifest = corpus
    kp = generate_keypair()
    out = tmp_path / "runs"
    model = TinyLM()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tr = TokenStream(tokens, CONTEXT, 2, 11, "train")
    va = TokenStream(tokens, CONTEXT, 2, 11, "val")
    backend = {"mode": "reproducibility", "deterministic_algorithms": True}

    with attested_pretraining_run(
            name="fixture-run", master_seed=11,
            config_params={"context": CONTEXT, "vocab": VOCAB, "steps": 3},
            root=out, corpus_manifest=manifest) as run:
        state, log = train(
            model=model, optimizer=opt, train_stream=tr, val_stream=va,
            device=torch.device("cpu"), total_steps=3, grad_accum=1,
            lr_peak=1e-3, warmup_steps=1, lr_min_ratio=0.1, grad_clip=1.0,
            eval_every=3, eval_batches=2, checkpoint_every=3,
            out_dir=run.dir, config={"fixture": True}, backend=backend)
    # finalise AFTER the context exits, so the status is the run's real one.
    rec = finalise(run, kp,
                   checkpoint=run.dir / "checkpoint.pt",
                   metrics_log=run.dir / "metrics.jsonl",
                   corpus_manifest=manifest,
                   final_metrics={"final_train_loss": log[-1]["train_loss"],
                                  "steps": state.step},
                   backend=backend)
    return rec, run, kp


# ---------------------------------------------------------------------------
# The record verifies
# ---------------------------------------------------------------------------
def test_record_verifies(signed):
    rec, _, _ = signed
    ok, problems = verify_record(rec)
    assert ok, problems


def test_record_names_the_artefacts_by_digest(signed):
    rec, _, _ = signed
    arts = rec["artifacts"]
    assert set(arts) == {"checkpoint", "metrics_log", "corpus_manifest"}
    assert all(len(d) == 64 for d in arts.values())


def test_corpus_identity_is_bound_into_the_record(signed):
    rec, _, _ = signed
    assert rec["dataset_digest"], "a record with no dataset identity could "\
                                  "describe a run on any corpus"
    assert len(rec["dataset_digest"]) == 64


def test_backend_mode_is_in_the_signed_payload(signed):
    rec, _, _ = signed
    assert rec["metrics"]["deterministic"] is True
    assert rec["metrics"]["backend"]["mode"] == "reproducibility"


def test_tampering_with_the_record_breaks_verification(signed):
    rec, _, _ = signed
    bad = json.loads(json.dumps(rec))
    bad["metrics"]["final_train_loss"] = 0.0001
    ok, problems = verify_record(bad)
    assert not ok and problems


def test_artefact_replacement_is_caught_even_though_the_signature_holds(signed):
    """The failure an attestation exists to prevent.

    `verify_record` alone says the record is intact and correctly signed; it
    cannot know the checkpoint it names was swapped afterwards.
    """
    rec, run, _ = signed
    ck = run.dir / "checkpoint.pt"
    ck.write_bytes(b"not a checkpoint")
    sig_ok, _ = verify_record(rec)
    assert sig_ok, "the signature should still verify: the record is unchanged"
    ok, problems = verify_artefacts(rec, base=run.dir)
    assert not ok
    assert any("checkpoint" in p for p in problems), problems


# ---------------------------------------------------------------------------
# What the record refuses to claim
# ---------------------------------------------------------------------------
def test_scope_statement_is_inside_the_signed_payload(signed):
    rec, _, _ = signed
    scope = rec["metrics"]["signature_scope"]
    assert scope == SIGNATURE_SCOPE
    joined = " ".join(scope["does_not_attest"]).lower()
    for claim in ("correct", "useful", "completed", "reproducible", "licensed"):
        assert claim in joined, f"scope does not disclaim {claim!r}"


def test_a_useless_run_signs_just_as_cleanly(tmp_path, corpus):
    """The point of the scope statement, demonstrated.

    A model trained for zero steps -- which has learned nothing by
    construction -- produces a record that verifies. Signature validity is
    therefore no evidence of quality, and anything downstream that treats it
    as such is wrong.
    """
    tokens, manifest = corpus
    kp = generate_keypair()
    model = TinyLM()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tr = TokenStream(tokens, CONTEXT, 2, 3, "train")
    with attested_pretraining_run(
            name="untrained", master_seed=3, config_params={"steps": 0},
            root=tmp_path / "r", corpus_manifest=manifest) as run:
        save_checkpoint(run.dir / "checkpoint.pt", model=model, optimizer=opt,
                        stream=tr, state=TrainState(), config={}, backend={})
    rec = finalise(run, kp, checkpoint=run.dir / "checkpoint.pt",
                   corpus_manifest=manifest,
                   final_metrics={"final_train_loss": None, "steps": 0})
    ok, problems = verify_record(rec)
    assert ok, problems
    assert "does_not_attest" in rec["metrics"]["signature_scope"]


def test_completeness_is_derived_from_the_run_not_asserted(signed):
    rec, _, _ = signed
    assert rec["status"] == "complete"
    assert "ran to the configured step count" in rec["metrics"]["completeness"]


def test_a_caller_cannot_forge_completeness(tmp_path, corpus):
    """`completeness` is overwritten from run.status, so passing it in the
    metrics cannot make an unfinished run look finished."""
    tokens, manifest = corpus
    kp = generate_keypair()
    with attested_pretraining_run(
            name="claims-complete", master_seed=5, config_params={},
            root=tmp_path / "r2", corpus_manifest=manifest) as run:
        pass
    rec = finalise(run, kp, corpus_manifest=manifest,
                   final_metrics={"completeness": "ALL DONE, SHIP IT"})
    assert rec["metrics"]["completeness"] != "ALL DONE, SHIP IT"


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------
def test_a_missing_artefact_is_refused_at_signing_time(tmp_path, corpus):
    _, manifest = corpus
    kp = generate_keypair()
    with attested_pretraining_run(
            name="missing", master_seed=1, config_params={},
            root=tmp_path / "r3", corpus_manifest=manifest) as run:
        pass
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        finalise(run, kp, checkpoint=run.dir / "nope.pt")


def test_a_record_with_no_artefacts_fails_artefact_verification(tmp_path, corpus):
    _, manifest = corpus
    kp = generate_keypair()
    with attested_pretraining_run(
            name="bare", master_seed=2, config_params={},
            root=tmp_path / "r4", corpus_manifest=manifest) as run:
        pass
    rec = finalise(run, kp)
    ok, problems = verify_artefacts(rec, base=run.dir)
    assert not ok
    assert any("names no artefacts" in p for p in problems)


def test_signing_inside_the_context_is_refused(tmp_path, corpus):
    """A record stamped "running" whatever happened trains the reader to
    ignore the field, so the mistake is refused rather than recorded."""
    _, manifest = corpus
    kp = generate_keypair()
    with pytest.raises(RuntimeError, match="still open"):
        with attested_pretraining_run(
                name="too-early", master_seed=9, config_params={},
                root=tmp_path / "r5", corpus_manifest=manifest) as run:
            finalise(run, kp, corpus_manifest=manifest)
