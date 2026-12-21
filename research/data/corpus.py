"""Corpus processing for Axis B: normalise, deduplicate, split, report.

Design rules this module enforces rather than documents
-------------------------------------------------------
1. **The test split is sealed.** `split()` returns train/validation/test, and
   the test ids are written once to a manifest with a digest. `assert_sealed()`
   fails if that manifest ever changes. Training on the final benchmark is a
   mistake you make silently; this makes it loud.

2. **Deduplication happens before splitting.** Near-duplicates across splits
   are the standard way held-out perplexity gets inflated. Documents are
   grouped by similarity first, then whole groups are assigned to one split,
   so two near-copies can never straddle the boundary.

3. **Assignment is by content hash, not by shuffling.** Re-running with the
   same corpus yields the same splits on any machine, with no RNG involved.
   Adding documents never moves existing ones between splits.

4. **Licences travel with the documents.** Every source carries a licence
   string, and the statistics report groups by it, so an artefact derived
   from restricted text cannot be assembled without it showing up.

No tokenizer here: see `bpe.py`.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable, Iterator, Sequence

SPLITS = ("train", "validation", "test")
DEFAULT_WEIGHTS = {"train": 0.90, "validation": 0.05, "test": 0.05}


def sha256_hex(s: str | bytes) -> str:
    if isinstance(s, str):
        s = s.encode("utf-8")
    return hashlib.sha256(s).hexdigest()


@dataclass
class Document:
    doc_id: str
    text: str
    source: str
    licence: str
    #: True when the licence forbids redistribution of the text or of
    #: artefacts derived from it. Gates B3 and B10.
    restricted: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return sha256_hex(self.text)


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
_WS = re.compile(r"[ \t\u00a0\u2000-\u200a]+")
_NL = re.compile(r"\n{3,}")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalise(text: str) -> str:
    """NFC, control characters stripped, whitespace collapsed, newlines capped.

    Deliberately conservative: no lowercasing, no punctuation stripping, no
    unicode folding beyond NFC. A specification corpus carries meaning in
    case and symbols, and an aggressive normaliser silently changes it.
    """
    text = unicodedata.normalize("NFC", text)
    text = _CTRL.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(_WS.sub(" ", line).rstrip() for line in text.split("\n"))
    return _NL.sub("\n\n", text).strip()


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------
def shingles(text: str, k: int = 5) -> set[int]:
    """Hashed word k-shingles, for near-duplicate detection."""
    words = text.split()
    if len(words) < k:
        return {hash(" ".join(words))} if words else set()
    return {hash(" ".join(words[i:i + k])) for i in range(len(words) - k + 1)}


def jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class DedupReport:
    input_count: int
    exact_duplicate_count: int
    near_duplicate_count: int
    group_count: int
    kept_count: int

    def as_dict(self) -> dict:
        return asdict(self)


def deduplicate(docs: Sequence[Document], *, threshold: float = 0.8,
                shingle_k: int = 5) -> tuple[list[list[Document]], DedupReport]:
    """Group documents into near-duplicate clusters, exact duplicates first.

    Returns (groups, report). Each group's first member is the representative;
    the whole group is later assigned to one split so no near-copy straddles
    the boundary.

    O(n^2) in the number of distinct documents. Fine for the corpus sizes in
    scope here; swap in MinHash+LSH before this becomes the bottleneck.
    """
    by_hash: dict[str, list[Document]] = {}
    for d in docs:
        by_hash.setdefault(d.sha256, []).append(d)
    exact_dupes = len(docs) - len(by_hash)

    reps = [v[0] for v in by_hash.values()]
    sigs = [shingles(r.text, shingle_k) for r in reps]

    groups: list[list[Document]] = []
    group_sigs: list[set[int]] = []
    near = 0
    for rep, sig in zip(reps, sigs):
        placed = False
        for gi, gsig in enumerate(group_sigs):
            if jaccard(sig, gsig) >= threshold:
                groups[gi].extend(by_hash[rep.sha256])
                near += 1
                placed = True
                break
        if not placed:
            groups.append(list(by_hash[rep.sha256]))
            group_sigs.append(sig)

    return groups, DedupReport(
        input_count=len(docs), exact_duplicate_count=exact_dupes,
        near_duplicate_count=near, group_count=len(groups),
        kept_count=len(groups),
    )


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def _bucket(key: str, salt: str) -> float:
    """Deterministic value in [0,1) from a key. No RNG, no machine dependence."""
    h = hashlib.sha256(f"{salt}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


@dataclass
class SplitResult:
    assignments: dict[str, str]          # doc_id -> split
    group_assignments: dict[str, str]    # group key -> split
    counts: dict[str, int]
    salt: str
    weights: dict[str, float]

    def ids(self, split: str) -> list[str]:
        return sorted(d for d, s in self.assignments.items() if s == split)


def split(groups: Sequence[Sequence[Document]], *, salt: str = "project1-v1",
          weights: dict[str, float] | None = None) -> SplitResult:
    """Assign whole duplicate-groups to splits by content hash."""
    w = dict(weights or DEFAULT_WEIGHTS)
    total = sum(w.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"split weights must sum to 1.0, got {total}")

    edges, acc = [], 0.0
    for name in SPLITS:
        acc += w[name]
        edges.append((name, acc))

    assignments: dict[str, str] = {}
    group_assignments: dict[str, str] = {}
    counts = {s: 0 for s in SPLITS}
    for g in groups:
        key = g[0].sha256
        u = _bucket(key, salt)
        chosen = next(name for name, edge in edges if u < edge)
        group_assignments[key] = chosen
        for d in g:
            assignments[d.doc_id] = chosen
            counts[chosen] += 1
    return SplitResult(assignments, group_assignments, counts, salt, w)


# ---------------------------------------------------------------------------
# Sealing the test split
# ---------------------------------------------------------------------------
def seal_test_split(result: SplitResult, path: Path) -> dict:
    """Write the test-split manifest once. Refuses to overwrite a different one."""
    ids = result.ids("test")
    manifest = {
        "schema": "project1.test-split.v1",
        "salt": result.salt,
        "weights": result.weights,
        "test_count": len(ids),
        "test_ids": ids,
        "digest": sha256_hex(json.dumps(ids, separators=(",", ":"))),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = json.loads(path.read_text())
        if existing.get("digest") != manifest["digest"]:
            raise RuntimeError(
                f"the sealed test split at {path} does not match the one just "
                f"computed ({existing.get('test_count')} ids vs {len(ids)}). "
                "The final benchmark must not change; investigate before "
                "deleting anything."
            )
        return existing
    path.write_text(json.dumps(manifest, indent=2))
    return manifest


def assert_sealed(result: SplitResult, path: Path) -> None:
    """Raise unless the current test split matches the sealed manifest."""
    if not path.exists():
        raise RuntimeError(f"no sealed test split at {path}; call seal_test_split first")
    sealed = json.loads(path.read_text())
    ids = result.ids("test")
    digest = sha256_hex(json.dumps(ids, separators=(",", ":")))
    if digest != sealed["digest"]:
        raise RuntimeError(
            "test split has drifted from the sealed manifest: "
            f"{len(ids)} ids now, {sealed['test_count']} sealed."
        )


def assert_no_leakage(result: SplitResult, groups: Sequence[Sequence[Document]]) -> None:
    """Every duplicate-group must sit entirely inside one split."""
    for g in groups:
        splits = {result.assignments[d.doc_id] for d in g}
        if len(splits) > 1:
            raise RuntimeError(
                f"duplicate group {g[0].doc_id!r} spans splits {sorted(splits)}; "
                "near-duplicates across the boundary inflate held-out metrics."
            )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def statistics(docs: Sequence[Document], result: SplitResult | None = None,
               dedup: DedupReport | None = None) -> dict:
    by_licence: dict[str, dict] = {}
    for d in docs:
        e = by_licence.setdefault(d.licence, {"documents": 0, "characters": 0,
                                              "restricted": d.restricted})
        e["documents"] += 1
        e["characters"] += len(d.text)
    out = {
        "documents": len(docs),
        "characters": sum(len(d.text) for d in docs),
        "words_whitespace": sum(len(d.text.split()) for d in docs),
        "sources": sorted({d.source for d in docs}),
        "by_licence": by_licence,
        "restricted_documents": sum(1 for d in docs if d.restricted),
        "restricted_note": (
            "Documents marked restricted may not be redistributed, and neither "
            "may datasets or model weights derived from them. This gates B3 "
            "and B10; resolve the licensing position in writing first."
        ),
    }
    if dedup:
        out["deduplication"] = dedup.as_dict()
    if result:
        out["splits"] = result.counts
        out["split_salt"] = result.salt
    return out


def iter_jsonl(path: Path) -> Iterator[Document]:
    """Read a corpus from JSON Lines. Each line needs doc_id, text, source, licence."""
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n}: invalid JSON: {exc}") from None
            missing = {"doc_id", "text", "source", "licence"} - r.keys()
            if missing:
                raise ValueError(f"{path}:{n}: missing field(s) {sorted(missing)}")
            yield Document(doc_id=r["doc_id"], text=r["text"], source=r["source"],
                           licence=r["licence"], restricted=bool(r.get("restricted")),
                           meta=r.get("meta", {}))
