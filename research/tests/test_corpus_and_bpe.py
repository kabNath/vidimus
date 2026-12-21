"""Tests for the B1 corpus pipeline and tokenizer.

Uses a small synthetic corpus committed under research/testdata/ -- invented
text, no licensing exposure, deterministic.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from research.data.bpe import BPETokenizer, TokenizerConfig  # noqa: E402
from research.data.corpus import (  # noqa: E402
    Document, assert_no_leakage, assert_sealed, deduplicate, iter_jsonl,
    jaccard, normalise, seal_test_split, shingles, split, statistics,
)

TESTDATA = ROOT / "testdata" / "mini_corpus.jsonl"


def docs() -> list[Document]:
    return list(iter_jsonl(TESTDATA))


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def test_normalise_collapses_whitespace_and_strips_controls():
    assert normalise("a\t\u00a0 b\x00c") == "a bc"
    assert normalise("x\r\ny") == "x\ny"
    assert normalise("a\n\n\n\n\nb") == "a\n\nb"


def test_normalise_preserves_case_and_symbols():
    s = "The UE SHALL apply §5.3.3.2 (RRCSetup)."
    assert normalise(s) == s


def test_normalise_is_idempotent():
    s = "  Mixed\u00a0\u00a0spacing\r\n\r\n\r\nand lines  "
    assert normalise(normalise(s)) == normalise(s)


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------
def test_exact_duplicates_are_collapsed():
    d = [Document("a", "same text here", "s", "L"),
         Document("b", "same text here", "s", "L"),
         Document("c", "different entirely", "s", "L")]
    groups, rep = deduplicate(d)
    assert rep.exact_duplicate_count == 1
    assert rep.group_count == 2


def test_near_duplicates_are_grouped():
    base = " ".join(f"word{i}" for i in range(40))
    d = [Document("a", base, "s", "L"),
         Document("b", base + " extra tail", "s", "L"),
         Document("c", " ".join(f"other{i}" for i in range(40)), "s", "L")]
    groups, rep = deduplicate(d, threshold=0.7)
    assert rep.group_count == 2
    sizes = sorted(len(g) for g in groups)
    assert sizes == [1, 2]


def test_jaccard_bounds():
    a = shingles("one two three four five six", 3)
    assert jaccard(a, a) == 1.0
    assert jaccard(a, set()) == 0.0


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def test_split_is_deterministic_across_runs():
    groups, _ = deduplicate(docs())
    a, b = split(groups), split(groups)
    assert a.assignments == b.assignments


def test_split_weights_must_sum_to_one():
    groups, _ = deduplicate(docs())
    with pytest.raises(ValueError, match="sum to 1.0"):
        split(groups, weights={"train": 0.5, "validation": 0.2, "test": 0.1})


def test_duplicate_groups_never_straddle_splits():
    groups, _ = deduplicate(docs(), threshold=0.7)
    res = split(groups)
    assert_no_leakage(res, groups)  # raises on failure


def test_adding_documents_does_not_move_existing_ones():
    """Hash assignment, not shuffling: the corpus can grow without
    invalidating earlier runs."""
    base = docs()
    g1, _ = deduplicate(base)
    before = split(g1).assignments

    extra = base + [Document(f"new{i}", f"a brand new document number {i}",
                             "synthetic", "CC0") for i in range(5)]
    g2, _ = deduplicate(extra)
    after = split(g2).assignments

    for doc_id, s in before.items():
        assert after[doc_id] == s, f"{doc_id} moved from {s} to {after[doc_id]}"


def test_every_document_lands_in_exactly_one_split():
    d = docs()
    groups, _ = deduplicate(d)
    res = split(groups)
    assert set(res.assignments) == {x.doc_id for x in d}
    assert sum(res.counts.values()) == len(d)


# ---------------------------------------------------------------------------
# Sealing the test split
# ---------------------------------------------------------------------------
def test_seal_then_assert_passes(tmp_path):
    groups, _ = deduplicate(docs())
    res = split(groups)
    m = seal_test_split(res, tmp_path / "test_split.json")
    assert m["test_count"] == len(res.ids("test"))
    assert_sealed(res, tmp_path / "test_split.json")


def test_sealed_split_refuses_to_change(tmp_path):
    groups, _ = deduplicate(docs())
    seal_test_split(split(groups), tmp_path / "s.json")
    # a different salt produces a different test set: must be refused
    other = split(groups, salt="different-salt")
    with pytest.raises(RuntimeError, match="does not match"):
        seal_test_split(other, tmp_path / "s.json")


def test_assert_sealed_detects_drift(tmp_path):
    groups, _ = deduplicate(docs())
    seal_test_split(split(groups), tmp_path / "s.json")
    with pytest.raises(RuntimeError, match="drifted"):
        assert_sealed(split(groups, salt="elsewhere"), tmp_path / "s.json")


def test_assert_sealed_requires_a_manifest(tmp_path):
    groups, _ = deduplicate(docs())
    with pytest.raises(RuntimeError, match="no sealed test split"):
        assert_sealed(split(groups), tmp_path / "absent.json")


# ---------------------------------------------------------------------------
# Statistics and licensing
# ---------------------------------------------------------------------------
def test_statistics_group_by_licence_and_flag_restricted():
    d = docs() + [Document("r1", "restricted body", "spec-vendor",
                           "3GPP/ETSI", restricted=True)]
    s = statistics(d)
    assert s["restricted_documents"] == 1
    assert s["by_licence"]["3GPP/ETSI"]["restricted"] is True
    assert "may not be redistributed" in s["restricted_note"]


def test_corpus_loader_rejects_missing_fields(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps({"doc_id": "a", "text": "t"}) + "\n")
    with pytest.raises(ValueError, match="missing field"):
        list(iter_jsonl(p))


def test_corpus_loader_reports_the_bad_line(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"doc_id":"a","text":"t","source":"s","licence":"L"}\nnot json\n')
    with pytest.raises(ValueError, match=":2:"):
        list(iter_jsonl(p))


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    texts = [d.text for d in docs()]
    return BPETokenizer.train(texts, TokenizerConfig(vocab_size=400))


def test_vocab_size_floor_is_enforced():
    with pytest.raises(ValueError, match="must exceed"):
        TokenizerConfig(vocab_size=200).validate()


def test_roundtrip_is_lossless_on_training_text(tok):
    for d in docs():
        assert tok.decode(tok.encode(d.text)) == d.text


def test_roundtrip_is_lossless_on_unseen_text_and_scripts(tok):
    for s in ["completely unseen sentence", "中文字符测试", "emoji 🙂 ok",
              "Ωmega ß ü", "", "   ", "a"]:
        assert tok.decode(tok.encode(s)) == s


def test_pre_tokenisation_is_lossless():
    """Every character must land in exactly one piece."""
    from research.data.bpe import _PIECE
    for s in ["   ", "a  b", "\n\nx", "  lead", "trail  ", "a\tb\n", "",
              "clause 5.3\n    indented line\n\n  spaced"]:
        assert "".join(_PIECE.findall(s)) == s


def test_roundtrip_preserves_indentation_and_blank_lines(tok):
    s = "5.3.3.2 Reception\n    The node shall act.\n\n    Otherwise it waits.\n"
    assert tok.decode(tok.encode(s)) == s


def test_no_out_of_vocabulary_failure(tok):
    """Byte-level: any input encodes, whatever it contains."""
    assert tok.encode("\x01\x02\xff raw bytes") is not None


def test_training_is_deterministic():
    texts = [d.text for d in docs()]
    a = BPETokenizer.train(texts, TokenizerConfig(vocab_size=350))
    b = BPETokenizer.train(texts, TokenizerConfig(vocab_size=350))
    assert a.merges == b.merges


def test_merges_reduce_token_count(tok):
    text = docs()[0].text
    raw = len(text.encode("utf-8"))
    assert len(tok.encode(text)) < raw


def test_fertility_reports_tokens_per_word(tok):
    f = tok.fertility([d.text for d in docs()])
    assert f["tokens"] > 0 and f["words"] > 0
    assert 0 < f["tokens_per_word"] < 20
    assert f["bytes_per_token"] > 1


def test_larger_vocabulary_lowers_fertility():
    texts = [d.text for d in docs()]
    small = BPETokenizer.train(texts, TokenizerConfig(vocab_size=300))
    large = BPETokenizer.train(texts, TokenizerConfig(vocab_size=600))
    assert (large.fertility(texts)["tokens_per_word"]
            <= small.fertility(texts)["tokens_per_word"])


def test_save_and_load_roundtrip(tmp_path, tok):
    p = tmp_path / "tok.json"
    tok.save(p)
    back = BPETokenizer.load(p)
    assert back.merges == tok.merges
    assert back.vocab_size == tok.vocab_size
    s = "a sentence to check equivalence after reload"
    assert back.encode(s) == tok.encode(s)


def test_load_rejects_an_unknown_schema(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"schema": "something.else", "merges": []}))
    with pytest.raises(ValueError, match="schema"):
        BPETokenizer.load(p)


def test_vocab_size_accounts_for_specials(tok):
    assert tok.vocab_size == 256 + len(tok.merges) + len(tok.cfg.special_tokens)
