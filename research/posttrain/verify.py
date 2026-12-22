"""Post-training stage 1-2: integrity, signer identity, and checkpoint inspection.

The distinction this file exists to enforce
-------------------------------------------
Cryptographic integrity and signer identity are different properties and a
valid signature establishes only the first.

  INTEGRITY  the record's bytes hash to its content_hash, and the signature
             over that hash verifies under the public key embedded in the
             record. This proves the record has not been altered since it was
             signed.

  IDENTITY   that the key which signed it belongs to whoever the record claims
             ran the experiment. A signature verifies under the key carried
             inside the same document, so a record that is entirely fabricated
             -- different weights, invented metrics, a fresh key -- verifies
             exactly as cleanly as a genuine one.

Identity needs an anchor outside the document: a key published in advance, a
fingerprint recorded in the repository, a transparency log. `trusted-keys.json`
is that anchor here.

The overnight run called `generate_keypair()` inside the training process. That
key existed only in memory, signed one record, and was discarded. The record
therefore has integrity and NO provenance: nothing ties that key to this lab,
this machine, or any prior commitment, and the private key no longer exists to
prove possession. `key_provenance` reports exactly that rather than letting a
green "signature valid" stand in for it. This is a real weakness in the run
that happened, not a hypothetical, and the fix is for the key to be generated
once, its fingerprint committed, and the private half kept outside the run.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from vidimus.audit.canonical import canonicalize
from vidimus.audit.signing import verify_hex
from vidimus.audit.keys import public_key_from_hex
from research.safe_load import load_checkpoint

CHUNK = 1 << 20


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Integrity, then identity, reported separately
# ---------------------------------------------------------------------------
def verify_record_integrity(record: dict) -> dict:
    """Does the record hash and verify under its own embedded key?"""
    out: dict[str, Any] = {"checks": {}}
    problems: list[str] = []

    for field in ("content_hash", "signature", "public_key"):
        if field not in record:
            problems.append(f"record has no {field}")
    if problems:
        return {"integrity_ok": False, "problems": problems, "checks": {}}

    signable = {k: v for k, v in record.items()
                if k not in ("content_hash", "signature", "public_key")}
    recomputed = hashlib.sha256(canonicalize(signable)).hexdigest()
    hash_ok = recomputed == record["content_hash"]
    out["checks"]["content_hash"] = {
        "recorded": record["content_hash"],
        "recomputed": recomputed,
        "ok": hash_ok,
    }
    if not hash_ok:
        problems.append("content_hash does not match the canonical payload: "
                        "the record has been altered since signing")

    try:
        pub = public_key_from_hex(record["public_key"])
        sig_ok = verify_hex(pub, record["signature"],
                            record["content_hash"].encode())
    except Exception as e:                                   # noqa: BLE001
        sig_ok = False
        problems.append(f"signature could not be checked: {type(e).__name__}: {e}")
    out["checks"]["signature"] = {"ok": sig_ok,
                                  "key_id": record.get("key_id")}
    if not sig_ok:
        problems.append("the signature does not verify under the embedded key")

    out["integrity_ok"] = hash_ok and sig_ok
    out["problems"] = problems
    out["what_this_proves"] = (
        "The record is byte-for-byte what was signed, under the key carried "
        "inside it. It does NOT establish who that key belongs to.")
    return out


def verify_signer_identity(record: dict, trusted_keys: Path | None) -> dict:
    """Is the signing key anchored anywhere outside this document?"""
    key_hex = record.get("public_key", "")
    key_id = record.get("key_id", "")
    out: dict[str, Any] = {
        "key_id": key_id,
        "public_key_prefix": key_hex[:16] + "..." if key_hex else None,
        "anchor": None,
        "identity_established": False,
    }

    if trusted_keys is None or not Path(trusted_keys).exists():
        out["anchor"] = "none: no trusted-keys file was supplied"
        out["explanation"] = (
            "Nothing outside the record vouches for this key. The signature "
            "proves the record is intact; it proves nothing about who "
            "produced it. Anyone can generate a key and sign a fabricated "
            "record that verifies identically.")
        return out

    try:
        trusted = json.loads(Path(trusted_keys).read_text())
    except json.JSONDecodeError as e:
        out["anchor"] = f"trusted-keys file is not valid JSON: {e}"
        return out

    entries = trusted if isinstance(trusted, list) else trusted.get("keys", [])
    match = None
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if entry.get("key_id") == key_id or entry.get("public_key") == key_hex:
            match = entry
            break
    if match is None:
        out["anchor"] = f"not listed in {Path(trusted_keys).name}"
        out["explanation"] = (
            f"The key that signed this record is not among the "
            f"{len(entries)} trusted key(s). The record is intact but "
            f"unattributed.")
        return out

    out["anchor"] = f"listed in {Path(trusted_keys).name}"
    out["trusted_entry"] = {k: v for k, v in match.items() if k != "public_key"}
    out["identity_established"] = True
    out["explanation"] = (
        "The signing key was registered in advance, so the record is "
        "attributable to that key's holder. Whether that holder is who they "
        "say they are is a question this file cannot answer.")
    return out


def classify_key_provenance(record: dict, trusted_keys: Path | None) -> dict:
    """The honest verdict, in one place."""
    integrity = verify_record_integrity(record)
    identity = verify_signer_identity(record, trusted_keys)
    if integrity["integrity_ok"] and identity["identity_established"]:
        verdict = "intact and attributable"
    elif integrity["integrity_ok"]:
        verdict = "intact but UNATTRIBUTED"
    else:
        verdict = "NOT INTACT"
    return {
        "verdict": verdict,
        "integrity": integrity,
        "identity": identity,
        "reminder": (
            "Neither property says anything about whether the model is any "
            "good. A record over a model that learned nothing verifies "
            "exactly as cleanly."),
    }


def verify_artefact_digests(record: dict, base: Path) -> dict:
    """Recompute each named artefact's digest against the files on disk."""
    arts = record.get("artifacts") or {}
    results = {}
    problems = []
    for label, digest in arts.items():
        found = None
        for candidate in sorted(Path(base).rglob("*")):
            if not candidate.is_file():
                continue
            if candidate.stat().st_size > 4e9:       # skip absurd files
                continue
            if file_sha256(candidate) == digest:
                found = candidate
                break
        results[label] = {
            "recorded_digest": digest,
            "found_at": str(found) if found else None,
            "ok": found is not None,
        }
        if found is None:
            problems.append(
                f"{label}: no file under {base} hashes to {digest[:16]}...")
    return {"artifacts": results, "all_present": not problems,
            "problems": problems}


# ---------------------------------------------------------------------------
# 2. Checkpoint inspection
# ---------------------------------------------------------------------------
def inspect_checkpoint(path: Path, *, expected_sha256: str | None = None) -> dict:
    """Open the checkpoint read-only and describe what is in it.

    Never writes to the checkpoint and never loads it onto a GPU: the point is
    to describe it, and a CPU load keeps this usable while a GPU is busy.
    """
    import torch

    path = Path(path)
    out: dict[str, Any] = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }
    if expected_sha256 is not None:
        out["sha256_matches_expected"] = out["sha256"] == expected_sha256
        if not out["sha256_matches_expected"]:
            out["sha256_expected"] = expected_sha256

    ck = load_checkpoint(path)
    out["keys"] = sorted(ck.keys())
    out["format_version"] = ck.get("format_version")

    model_sd = ck.get("model", {})
    # Deduplicate by storage: the head is tied to the token embedding, so both
    # appear in the state_dict pointing at one tensor. Summing numel() counts
    # that tensor twice and overstates the model -- 110.9M instead of 98.3M on
    # the WikiText run, a number that would then go straight into the model
    # card. Counted once, by storage identity.
    seen: set[int] = set()
    n_params = 0
    tied: list[str] = []
    for name, t in model_sd.items():
        if not hasattr(t, "numel"):
            continue
        ptr = t.untyped_storage().data_ptr() if hasattr(t, "untyped_storage") \
            else t.storage().data_ptr()
        if ptr in seen:
            tied.append(name)
            continue
        seen.add(ptr)
        n_params += t.numel()
    raw_sum = sum(t.numel() for t in model_sd.values() if hasattr(t, "numel"))
    out["model"] = {
        "tensors": len(model_sd),
        "parameters": n_params,
        "parameters_millions": round(n_params / 1e6, 4),
        "parameters_counting_tied_twice": raw_sum,
        "tied_tensors": tied,
        "dtypes": sorted({str(t.dtype) for t in model_sd.values()
                          if hasattr(t, "dtype")}),
    }

    # Non-finite scan. A checkpoint with a NaN anywhere is unusable, and the
    # loss curve may never have shown it: a NaN in one unused head would not
    # move the mean loss much.
    bad: dict[str, dict] = {}
    for name, t in model_sd.items():
        if not hasattr(t, "numel") or t.numel() == 0:
            continue
        tf = t.float()
        n_nan = int(torch.isnan(tf).sum())
        n_inf = int(torch.isinf(tf).sum())
        if n_nan or n_inf:
            bad[name] = {"nan": n_nan, "inf": n_inf}
    out["model"]["non_finite_tensors"] = bad
    out["model"]["all_finite"] = not bad

    # Weight statistics, so an obviously collapsed or exploded model shows.
    stats = {}
    for name in list(model_sd)[:200]:
        t = model_sd[name]
        if not hasattr(t, "numel") or t.numel() == 0:
            continue
        tf = t.float()
        stats[name] = {"shape": list(t.shape),
                       "mean": round(float(tf.mean()), 6),
                       "std": round(float(tf.std()), 6),
                       "absmax": round(float(tf.abs().max()), 6)}
    out["model"]["tensor_stats"] = stats
    allmax = max((s["absmax"] for s in stats.values()), default=0.0)
    out["model"]["max_abs_weight"] = allmax
    if allmax > 1e3:
        out["model"]["warning"] = (
            f"largest absolute weight is {allmax:.1f}; weights this large "
            f"usually mean the run diverged even if the loss looked finite")

    opt = ck.get("optimizer") or {}
    opt_state = opt.get("state", {})
    out["optimizer"] = {
        "present": bool(opt),
        "param_groups": len(opt.get("param_groups", [])),
        "state_entries": len(opt_state),
        "lr_at_save": (opt.get("param_groups", [{}])[0].get("lr")
                       if opt.get("param_groups") else None),
    }
    # Adam's second moment going to zero means the optimiser stopped moving.
    exp_avg_sq = [v["exp_avg_sq"] for v in opt_state.values()
                  if isinstance(v, dict) and "exp_avg_sq" in v]
    if exp_avg_sq:
        import torch as _t
        means = [float(v.float().mean()) for v in exp_avg_sq]
        out["optimizer"]["exp_avg_sq_mean"] = round(sum(means) / len(means), 10)
        out["optimizer"]["exp_avg_sq_all_finite"] = all(
            math.isfinite(m) for m in means)

    ts = ck.get("train_state") or {}
    out["train_state"] = ts
    out["stream_state"] = ck.get("stream")
    out["backend"] = ck.get("backend")
    cfg = ck.get("config") or {}
    out["config_keys"] = sorted(cfg.keys())
    out["config"] = cfg

    out["rng_restorable"] = {
        "torch_cpu": ck.get("torch_rng") is not None,
        "cuda": ck.get("cuda_rng") is not None,
    }

    # Is a separate best checkpoint available?
    best = path.parent / "checkpoint.best.pt"
    out["best_checkpoint"] = {
        "path": str(best),
        "exists": best.exists(),
        "note": ("the trainer writes one rolling checkpoint and marks the best "
                 "validation step in metrics.jsonl with is_best; it does not "
                 "write a separate best-weights file, so the weights here are "
                 "the LAST step, not the best-validation step"),
    }
    return out
