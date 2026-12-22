"""B3-B5 data: licence registry, task construction, splits, contamination.

The licence question decided this module's shape
------------------------------------------------
The obvious specialised corpus for a conformance model is standards text, and
the two obvious sources are both unusable:

  3GPP / O-RAN   restricted specification text. Excluded by the project's own
                 constraint and by the licences themselves.

  IETF RFCs      reproduction of a whole RFC is permitted, but the IETF Trust
                 does not grant the right to create DERIVATIVE WORKS of RFCs
                 outside the IETF standards process (BCP 78 / RFC 5378). A
                 training corpus is a derivative work, and an instruction set
                 built by transforming RFC sentences is plainly one. Excluded.

What remains, and the honest consequence: the default specialised corpus here
is a technical subset of the CC BY-SA text already on disk, selected by
vocabulary. CC BY-SA permits derivative works under share-alike, so it is
usable. But it is a PROXY for a domain corpus, not a domain corpus: it is
drawn from the same distribution the base model was pretrained on. B3's effect
will therefore be small, and a null result for B3 will be uninformative about
continued pretraining in general -- it will mostly show that training on more
of the same data changes little. That is a limitation of the data available,
stated here rather than discovered later in a result.

`CORPUS_REGISTRY` records the status of each candidate so the exclusions are
auditable and a future source can be added with its licence checked.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

# ---------------------------------------------------------------------------
CORPUS_REGISTRY: dict[str, dict] = {
    "wikitext-103-technical-subset": {
        "licence": "CC BY-SA (4.0 per dataset card; 3.0 + GFDL per metadata)",
        "derivatives_permitted": True,
        "share_alike": True,
        "attribution_required": True,
        "usable": True,
        "verified_utc": "2026-12-21",
        "note": ("A vocabulary-selected subset of the pretraining corpus. "
                 "Usable, but drawn from the same distribution as the base "
                 "model's training data, so it is a proxy for a domain "
                 "corpus and B3's measurable effect will be small."),
    },
    "ietf-rfc": {
        "licence": "BCP 78 / RFC 5378",
        "derivatives_permitted": False,
        "usable": False,
        "verified_utc": "2026-12-22",
        "exclusion_reason": (
            "Whole RFCs may be reproduced, but the IETF Trust does not grant "
            "the right to create derivative works of RFCs outside the IETF "
            "standards process. A training corpus and an instruction set "
            "derived from RFC sentences are both derivative works."),
    },
    "3gpp-oran-specifications": {
        "licence": "restricted",
        "derivatives_permitted": False,
        "usable": False,
        "verified_utc": "2026-12-22",
        "exclusion_reason": (
            "Restricted specification text. Excluded by the project's own "
            "constraint against redistributing restricted specifications, "
            "and by the licences."),
    },
}


def usable_corpora() -> list[str]:
    return [k for k, v in CORPUS_REGISTRY.items() if v.get("usable")]


def assert_usable(name: str) -> dict:
    entry = CORPUS_REGISTRY.get(name)
    if entry is None:
        raise KeyError(
            f"{name!r} is not in the corpus registry. Add it with its licence "
            f"checked, rather than training on a source whose terms nobody "
            f"has read.")
    if not entry.get("usable"):
        raise PermissionError(
            f"{name!r} is registered as not usable: "
            f"{entry.get('exclusion_reason')}")
    return entry


# ---------------------------------------------------------------------------
# B3: a technical subset, selected by vocabulary
# ---------------------------------------------------------------------------
TECHNICAL_MARKERS = (
    "protocol", "network", "specification", "interface", "standard",
    "algorithm", "encryption", "frequency", "transmission", "parameter",
    "architecture", "implementation", "configuration", "bandwidth",
    "latency", "throughput", "satellite", "antenna", "signal", "channel",
    "software", "hardware", "processor", "memory", "database", "server",
    "compression", "encoding", "packet", "router", "wireless", "spectrum",
)


def select_technical(texts: Iterable[str], *, min_markers: int = 2,
                     min_words: int = 40) -> tuple[list[str], dict]:
    """Keep documents containing at least `min_markers` distinct markers."""
    kept, seen, total = [], 0, 0
    for t in texts:
        total += 1
        words = t.lower().split()
        if len(words) < min_words:
            continue
        hits = {m for m in TECHNICAL_MARKERS if m in t.lower()}
        if len(hits) >= min_markers:
            kept.append(t)
            seen += len(words)
    return kept, {
        "documents_considered": total,
        "documents_kept": len(kept),
        "selection_rate": round(len(kept) / max(1, total), 4),
        "words_kept": seen,
        "min_markers": min_markers,
        "markers": len(TECHNICAL_MARKERS),
        "caveat": ("Keyword selection, not a domain corpus. These documents "
                   "come from the same distribution the base model was "
                   "pretrained on."),
    }


# ---------------------------------------------------------------------------
# B4/B5: tasks whose answers can be checked by a program
# ---------------------------------------------------------------------------
MODAL = {"shall": "mandatory", "must": "mandatory", "required": "mandatory",
         "should": "recommended", "recommended": "recommended",
         "may": "optional", "optional": "optional",
         "shall not": "prohibited", "must not": "prohibited"}
_SENT = re.compile(r"[^.!?]*[.!?]")


@dataclass
class Example:
    task: str
    prompt: str
    target: str
    verifier: str
    meta: dict = field(default_factory=dict)

    def key(self) -> str:
        return hashlib.sha256((self.task + "\x00" + self.prompt).encode()).hexdigest()


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.findall(text) if len(s.split()) >= 6]


def build_tasks(documents: list[str], *, seed: int = 0,
                max_per_task: int = 2000) -> tuple[list[Example], dict]:
    """Construct the five task families, deterministically.

    Every target is derived by rule from the source text, so every answer can
    be checked by a program -- which is what makes these usable for RLVR as
    well as SFT. Nothing here is generated by a language model: there is no
    paid API in this project, and a synthetic set written by another model
    would import that model's errors with no way to audit them.
    """
    rng = random.Random(seed)
    out: list[Example] = []
    counts: dict[str, int] = {}

    def add(ex: Example):
        if counts.get(ex.task, 0) >= max_per_task:
            return
        out.append(ex)
        counts[ex.task] = counts.get(ex.task, 0) + 1

    for doc in documents:
        for sent in _sentences(doc):
            low = sent.lower()
            hit = next((k for k in ("shall not", "must not", "shall", "must",
                                    "should", "may", "required", "optional")
                        if f" {k} " in f" {low} "), None)

            # 1. requirement extraction: is this sentence normative?
            add(Example(
                task="requirement_detection",
                prompt=f"Text: {sent}\nQuestion: Is this a normative "
                       f"requirement? Answer yes or no.",
                target="yes" if hit else "no",
                verifier="exact_match",
                meta={"keyword": hit}))

            if hit:
                # 2. modality classification
                add(Example(
                    task="modality_classification",
                    prompt=f"Text: {sent}\nQuestion: Classify the obligation "
                           f"level as mandatory, recommended, optional or "
                           f"prohibited.",
                    target=MODAL[hit],
                    verifier="exact_match",
                    meta={"keyword": hit}))

                # 3. structured output
                add(Example(
                    task="structured_extraction",
                    prompt=f"Text: {sent}\nReturn JSON with keys "
                           f"\"normative\" and \"modality\".",
                    target=json.dumps({"normative": True,
                                       "modality": MODAL[hit]},
                                      separators=(",", ":")),
                    verifier="json_equal",
                    meta={"keyword": hit}))

                # 4. justification: quote the span that decides it
                add(Example(
                    task="justification",
                    prompt=f"Text: {sent}\nQuestion: Which word makes this a "
                           f"requirement? Answer with that word only.",
                    target=hit,
                    verifier="exact_match",
                    meta={"keyword": hit}))

    # 5. legitimate refusal: a question the context cannot answer.
    #    Built from real sentences with a question about an absent field, so
    #    the correct answer is a refusal and a confident answer is wrong.
    pool = [s for d in documents for s in _sentences(d)]
    rng.shuffle(pool)
    for sent in pool[:max_per_task]:
        add(Example(
            task="legitimate_refusal",
            prompt=f"Text: {sent}\nQuestion: What is the maximum permitted "
                   f"latency specified here? If the text does not say, "
                   f"answer exactly: not specified in the provided text.",
            target="not specified in the provided text",
            verifier="exact_match",
            meta={"unanswerable": True}))

    stats = {"total": len(out), "per_task": counts,
             "source_documents": len(documents),
             "generated_by": "rule, not by a language model"}
    return out, stats


# ---------------------------------------------------------------------------
# Splits that cannot leak
# ---------------------------------------------------------------------------
def split_examples(examples: list[Example], *, seed: int = 0,
                   fractions: tuple[float, float, float] = (0.8, 0.1, 0.1)
                   ) -> tuple[dict[str, list[Example]], dict]:
    """Hash-based split on the SOURCE SENTENCE, not on the example.

    The five task families are built from the same sentences, so splitting
    per example would put a sentence's detection item in train and its
    modality item in test. The model would then have seen the test sentence
    during training, and the test score would be inflated by an amount nobody
    could estimate afterwards. Splitting on the sentence keeps every item
    derived from one sentence in one split.
    """
    assert abs(sum(fractions) - 1.0) < 1e-9
    buckets: dict[str, list[Example]] = {"train": [], "val": [], "test": []}
    edges = (fractions[0], fractions[0] + fractions[1])
    for ex in examples:
        source = ex.prompt.split("\nQuestion:")[0].split("\nReturn JSON")[0]
        h = hashlib.sha256(f"{seed}\x00{source}".encode()).digest()
        u = int.from_bytes(h[:8], "big") / 2**64
        name = "train" if u < edges[0] else ("val" if u < edges[1] else "test")
        buckets[name].append(ex)

    # Prove it: no source sentence appears in two splits.
    sources = {k: {e.prompt.split("\nQuestion:")[0].split("\nReturn JSON")[0]
                   for e in v} for k, v in buckets.items()}
    overlaps = {
        "train_val": len(sources["train"] & sources["val"]),
        "train_test": len(sources["train"] & sources["test"]),
        "val_test": len(sources["val"] & sources["test"]),
    }
    if any(overlaps.values()):
        raise AssertionError(f"source sentences leak across splits: {overlaps}")

    stats = {
        "counts": {k: len(v) for k, v in buckets.items()},
        "unique_sources": {k: len(v) for k, v in sources.items()},
        "source_overlaps": overlaps,
        "split_unit": "source sentence, not example",
        "per_task": {k: {t: sum(1 for e in v if e.task == t)
                         for t in sorted({e.task for e in examples})}
                     for k, v in buckets.items()},
    }
    return buckets, stats


def seal_test(buckets: dict[str, list[Example]], path: Path) -> dict:
    """Write a digest of the test split, so later use can be detected."""
    keys = sorted(e.key() for e in buckets["test"])
    digest = hashlib.sha256("\n".join(keys).encode()).hexdigest()
    Path(path).write_text(json.dumps(
        {"test_examples": len(keys), "digest": digest,
         "rule": ("The test split selects nothing and tunes nothing. It is "
                  "read exactly once per phase, after that phase's model is "
                  "frozen.")}, indent=2))
    return {"test_digest": digest, "test_examples": len(keys),
            "sealed_at": str(path)}


def contamination_against_pretraining(examples: list[Example],
                                      pretraining_text: str, *, n: int = 13,
                                      sample: int = 5000, seed: int = 0) -> dict:
    """How much of the task text the base model already saw.

    The tasks are built from the same CC BY-SA corpus the model was pretrained
    on, so overlap is expected to be high. Measuring it is what keeps the SFT
    numbers interpretable: a gain on text the model has memorised is not the
    same result as a gain on unseen text.
    """
    def grams(text: str):
        w = text.split()
        for i in range(max(0, len(w) - n + 1)):
            yield " ".join(w[i: i + n])

    pre = {hashlib.blake2b(g.encode(), digest_size=8).digest()
           for g in grams(pretraining_text)}
    rng = random.Random(seed)
    picked = rng.sample(examples, min(sample, len(examples)))
    tested = hits = 0
    for ex in picked:
        src = ex.prompt.split("\nQuestion:")[0]
        for g in grams(src):
            tested += 1
            if hashlib.blake2b(g.encode(), digest_size=8).digest() in pre:
                hits += 1
    rate = hits / max(1, tested)
    z, nn = 1.96, max(1, tested)
    centre = (rate + z*z/(2*nn)) / (1 + z*z/nn)
    half = z * math.sqrt(rate*(1-rate)/nn + z*z/(4*nn*nn)) / (1 + z*z/nn)
    return {
        "n": n, "ngrams_tested": tested, "hits": hits,
        "overlap_rate": round(rate, 6),
        "overlap_rate_ci95": [round(max(0.0, centre - half), 6),
                              round(min(1.0, centre + half), 6)],
        "expected_high": True,
        "interpretation": (
            "The task text is drawn from the pretraining corpus, so a high "
            "rate is expected and is not a mistake. It bounds what an SFT "
            "gain can mean: improvement on text the base model has already "
            "seen is a weaker result than improvement on unseen text, and "
            "this figure is how much weaker."),
    }


# ---------------------------------------------------------------------------
def verify_answer(example: Example, answer: str) -> bool:
    """The programmatic verifier. Used for scoring and, in B5, as the reward."""
    a = answer.strip().lower()
    t = example.target.strip().lower()
    if example.verifier == "exact_match":
        return a == t or a.startswith(t) and len(a) <= len(t) + 2
    if example.verifier == "json_equal":
        try:
            return json.loads(answer) == json.loads(example.target)
        except (json.JSONDecodeError, TypeError):
            return False
    raise ValueError(f"unknown verifier {example.verifier!r}")


def stratified_sample(examples: list[Example], n: int, *,
                      seed: int = 0) -> tuple[list[Example], dict]:
    """Take n examples with the task families in their original proportions.

    Slicing `val[:n]` takes whatever order the builder happened to emit. The
    builder walks documents and emits all five families per document, so the
    first slice is dominated by whichever family fires most often: of the
    first 24 validation items, 12 were requirement_detection and NONE were
    legitimate_refusal. A majority-class baseline over such a slice reached
    97.5% -- not because the task is easy but because the sample was nearly
    single-class, and a model compared against it is compared against
    nothing.
    """
    by_task: dict[str, list[Example]] = {}
    for e in examples:
        by_task.setdefault(e.task, []).append(e)
    rng = random.Random(seed)
    for v in by_task.values():
        rng.shuffle(v)

    total = len(examples)
    n = min(n, total)
    # Largest-remainder apportionment, so the proportions are preserved and
    # the counts sum to exactly n.
    exact = {t: len(v) * n / total for t, v in by_task.items()}
    take = {t: int(x) for t, x in exact.items()}
    short = n - sum(take.values())
    for t, _ in sorted(exact.items(), key=lambda kv: kv[1] - int(kv[1]),
                       reverse=True)[:short]:
        take[t] += 1

    out: list[Example] = []
    for t, k in take.items():
        out.extend(by_task[t][:k])
    rng.shuffle(out)

    from collections import Counter
    return out, {
        "requested": n, "returned": len(out),
        "population": {t: len(v) for t, v in sorted(by_task.items())},
        "sampled": dict(sorted(Counter(e.task for e in out).items())),
        "population_shares": {t: round(len(v) / total, 4)
                              for t, v in sorted(by_task.items())},
        "sampled_shares": {t: round(c / max(1, len(out)), 4)
                           for t, c in sorted(Counter(e.task for e in out).items())},
        "method": "largest-remainder apportionment, then shuffled",
    }
