"""B1: our byte-level BPE against an independent reference implementation.

Why a reference comparison and not more self-tests
--------------------------------------------------
`test_corpus_and_bpe.py` checks our BPE against its own idea of correctness:
round-trip, determinism, vocabulary bounds. Those pass just as happily if the
merge-application rule is subtly wrong — if, say, merges are applied
left-to-right in one pass instead of lowest-rank-first to fixed point. The
tokenizer would still be lossless, still deterministic, still the right size,
and would still produce a *different* segmentation from everyone else's. We
would notice only when a published fertility number failed to reproduce, or
when weights trained with it behaved oddly against a reference corpus.

So this file pins the merge-application rule against huggingface `tokenizers`,
a Rust implementation written by other people from the same published
algorithm. Agreement across two independent implementations is evidence the
rule is the standard one; our own tests cannot give that.

What is and is not compared
---------------------------
Only the BPE merge application. Our pre-tokenizer splits on `\\s*\\S+|\\s+`,
GPT-2's regex is different, and the two make different *words*; comparing
whole pipelines would compare pre-tokenizers and tell us nothing about BPE.
The test therefore pre-tokenizes with ours, then asks both implementations to
encode each resulting word, with the same vocabulary and the same merge list
in the same order.

Translation between representations is the fiddly part and is itself a claim
worth stating: ours numbers tokens compactly (0-255 are bytes, 256+i is the
i-th merge) and carries merges as id pairs; huggingface keys its vocabulary by
the GPT-2 byte-to-unicode string encoding. `_to_hf` performs that mapping, and
`test_translation_is_faithful` checks the mapping itself before any comparison
relies on it — a bug there could otherwise make both sides agree on the wrong
answer, or disagree for a reason that has nothing to do with BPE.

Skipped, not failed, when `tokenizers` is absent: this is a cross-check, and a
missing optional dependency is not a defect in our code.
"""

from __future__ import annotations

import pytest

from research.data.bpe import BPETokenizer, TokenizerConfig, _words

tokenizers = pytest.importorskip(
    "tokenizers", reason="reference implementation not installed")
from tokenizers import Tokenizer, models  # noqa: E402

CORPUS = [
    "The UE shall apply the configuration provided by the network.",
    "A conformance statement shall be verifiable against the specification.",
    "the the the the configuration configuration network network",
    "Numbers 3GPP 38.331 5.3.5.3 and release 17 appear in requirements.",
    "caf\u00e9 na\u00efve \u00fcber \u4e2d\u6587 \u0440\u0443\u0441\u0441\u043a\u0438\u0439",
    "   leading and trailing   whitespace   ",
    "hyphen-separated, punctuation; and (parentheses).",
]
PROBES = [
    "the configuration",
    "The UE shall apply",
    "configuration",
    "caf\u00e9",
    "\u4e2d\u6587",
    "38.331",
    "   ",
    "a",
    "zzzzzzzz",            # never seen in training: pure byte fallback
    "the-the-the",
]


def _byte_to_unicode() -> dict[int, str]:
    """GPT-2's byte-to-unicode table, as huggingface keys its vocabulary.

    Printable ASCII and Latin-1 ranges map to themselves; every other byte maps
    to a codepoint at 256+n, so a vocabulary entry is always a valid string with
    no control characters.
    """
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("\u00a1"), ord("\u00ac") + 1))
          + list(range(ord("\u00ae"), ord("\u00ff") + 1)))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = _byte_to_unicode()


def _token_string(tok: BPETokenizer, token_id: int) -> str:
    """Our token id -> huggingface's vocabulary key."""
    return "".join(B2U[b] for b in tok._expand(token_id))


def _to_hf(tok: BPETokenizer):
    """Build a huggingface BPE carrying our exact vocabulary and merge order.

    `tokenizers` 1.x separates construction from use: `Tokenizer` is the
    definition and `.compile()` returns the object that encodes. Returning the
    compiled one keeps the call sites below reading as plain encode calls.
    """
    vocab = {_token_string(tok, i): i
             for i in range(256 + len(tok.merges))}
    merges = [(_token_string(tok, a), _token_string(tok, b))
              for a, b in tok.merges]
    tok_obj = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    # tokenizers 1.x separates construction from use: `Tokenizer` is the
    # definition and `.compile()` returns the object that encodes. 0.21.x
    # encodes directly. Support both, so the cross-check does not silently
    # vanish when the pinned version moves.
    return tok_obj.compile() if hasattr(tok_obj, "compile") else tok_obj


@pytest.fixture(scope="module")
def trained() -> BPETokenizer:
    return BPETokenizer.train(CORPUS, TokenizerConfig(vocab_size=400))


# ---------------------------------------------------------------------------
# The translation layer, checked before anything depends on it
# ---------------------------------------------------------------------------
def test_translation_is_faithful(trained):
    """Every token's string must decode back to the same bytes.

    If this is wrong, a later comparison could agree on the wrong answer or
    disagree for a reason unrelated to BPE.
    """
    u2b = {v: k for k, v in B2U.items()}
    for i in range(256 + len(trained.merges)):
        s = _token_string(trained, i)
        assert bytes(u2b[ch] for ch in s) == bytes(trained._expand(i)), (
            f"token {i} does not survive translation")


def test_all_256_bytes_have_distinct_strings():
    assert len(set(B2U.values())) == 256
    assert all(len(v) == 1 for v in B2U.values())


def test_vocabulary_keys_are_unique(trained):
    """Two tokens sharing a key would silently collapse in the reference."""
    keys = [_token_string(trained, i) for i in range(256 + len(trained.merges))]
    assert len(set(keys)) == len(keys)


# ---------------------------------------------------------------------------
# The comparison the file exists for
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text", PROBES)
def test_merge_application_matches_reference(trained, text):
    ref = _to_hf(trained)
    for word in _words(text, split=True):
        raw = bytes(word)
        ours = trained._merge_word(list(word))
        theirs = ref.encode("".join(B2U[b] for b in raw)).ids
        assert ours == theirs, (
            f"segmentation differs for {raw!r}\n"
            f"  ours  : {ours} -> {[_token_string(trained, i) for i in ours]}\n"
            f"  theirs: {theirs} -> {[_token_string(trained, i) for i in theirs]}")


def test_whole_corpus_matches_reference(trained):
    """Every word of the training corpus, not only the hand-picked probes."""
    ref = _to_hf(trained)
    checked = 0
    for text in CORPUS:
        for word in _words(text, split=True):
            ours = trained._merge_word(list(word))
            theirs = ref.encode("".join(B2U[b] for b in bytes(word))).ids
            assert ours == theirs, f"differs for {bytes(word)!r}"
            checked += 1
    assert checked > 40, f"only {checked} words compared; corpus too small"


def test_unseen_bytes_fall_back_identically(trained):
    """Text with no learned merges must segment to bare bytes in both."""
    ref = _to_hf(trained)
    for word in _words("\u00f0\u0178\u2122\u00a0 \u2603", split=True):
        ours = trained._merge_word(list(word))
        theirs = ref.encode("".join(B2U[b] for b in bytes(word))).ids
        assert ours == theirs


def test_reference_disagrees_when_merge_order_is_corrupted(trained):
    """The comparison must be capable of failing.

    A test that passes against a deliberately broken merge order proves
    nothing. Swapping the two highest-priority merges must change at least one
    segmentation; if it does not, this file is not actually testing the rule.
    """
    assert len(trained.merges) > 4
    broken = BPETokenizer(
        [trained.merges[1], trained.merges[0]] + list(trained.merges[2:]),
        trained.cfg)
    ref = _to_hf(trained)
    differs = False
    for text in CORPUS:
        for word in _words(text, split=True):
            theirs = ref.encode("".join(B2U[b] for b in bytes(word))).ids
            if broken._merge_word(list(word)) != theirs:
                differs = True
                break
        if differs:
            break
    assert differs, "corrupting the merge order changed no segmentation"


def test_fertility_is_reported_against_the_reference(trained):
    """Fertility is a published number, so it must not come from our side alone."""
    ref = _to_hf(trained)
    ours_total = theirs_total = n_bytes = 0
    for text in CORPUS:
        for word in _words(text, split=True):
            raw = bytes(word)
            ours_total += len(trained._merge_word(list(word)))
            theirs_total += len(ref.encode("".join(B2U[b] for b in raw)).ids)
            n_bytes += len(raw)
    assert ours_total == theirs_total, (
        f"token counts differ: ours {ours_total}, reference {theirs_total}")
    assert n_bytes > 0 and ours_total > 0
