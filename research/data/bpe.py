"""Byte-level BPE tokenizer: training, encoding, decoding, evaluation.

Pure Python and dependency-free, so it runs anywhere the rest of the research
code does and can be read end to end. It is not fast: training is O(merges x
corpus) and is meant for the corpus sizes in scope, not for a web crawl. Swap
in HuggingFace `tokenizers` when throughput matters; the serialised format
here is deliberately simple enough to convert.

Byte-level means every input encodes and decodes losslessly, whatever the
script, with no UNK token and no out-of-vocabulary failure mode. The base
vocabulary is the 256 byte values, so `vocab_size` must exceed 256 plus the
number of special tokens.

Evaluation
----------
`fertility()` reports tokens per whitespace word on held-out text. It is the
number to watch when choosing a vocabulary size: a 50k vocabulary on a small
model spends most of its compute in the output head (see the budget table in
the architecture report), and a domain corpus usually reaches good fertility
with far less.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

BYTE_VOCAB = 256


@dataclass
class TokenizerConfig:
    vocab_size: int = 8192
    special_tokens: tuple[str, ...] = ("<|endoftext|>",)
    #: Pre-split text into pieces before counting pairs, so merges never
    #: cross a word boundary. Keeps the merge table interpretable and stops
    #: the tokenizer learning corpus-specific multi-word phrases.
    split_on_whitespace: bool = True

    def validate(self) -> None:
        floor = BYTE_VOCAB + len(self.special_tokens)
        if self.vocab_size <= floor:
            raise ValueError(
                f"vocab_size must exceed {floor} (256 bytes + "
                f"{len(self.special_tokens)} special tokens), got {self.vocab_size}"
            )


#: Pre-tokenisation pattern. Every character of the input falls into exactly
#: one piece: either leading whitespace plus a run of non-whitespace, or a run
#: of whitespace with no following non-whitespace. Concatenating the pieces
#: reproduces the input byte for byte, which is what makes encode/decode
#: lossless on indentation, blank lines and trailing spaces.
#:
#: An earlier version used `text.split()`, which silently dropped runs of
#: whitespace: "   " round-tripped to "". The test suite caught it. For a
#: specification corpus that is not cosmetic -- clause indentation and blank
#: lines carry structure.
_PIECE = re.compile(r"\s*\S+|\s+")


def _words(text: str, split: bool) -> list[tuple[int, ...]]:
    if not split:
        return [tuple(text.encode("utf-8"))] if text else []
    return [tuple(p.encode("utf-8")) for p in _PIECE.findall(text)]


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None,
                 cfg: TokenizerConfig | None = None):
        self.cfg = cfg or TokenizerConfig()
        self.merges: list[tuple[int, int]] = merges or []
        self._rank = {pair: i for i, pair in enumerate(self.merges)}
        self._specials = {t: BYTE_VOCAB + len(self.merges) + i
                          for i, t in enumerate(self.cfg.special_tokens)}

    # -- training ----------------------------------------------------------
    @classmethod
    def train(cls, texts: Iterable[str], cfg: TokenizerConfig | None = None,
              *, verbose: bool = False) -> "BPETokenizer":
        cfg = cfg or TokenizerConfig()
        cfg.validate()
        target_merges = cfg.vocab_size - BYTE_VOCAB - len(cfg.special_tokens)

        counts: Counter[tuple[int, ...]] = Counter()
        for t in texts:
            counts.update(_words(t, cfg.split_on_whitespace))
        if not counts:
            raise ValueError("no training text")

        seqs = {w: list(w) for w in counts}
        merges: list[tuple[int, int]] = []
        next_id = BYTE_VOCAB

        for step in range(target_merges):
            pairs: Counter[tuple[int, int]] = Counter()
            for w, freq in counts.items():
                s = seqs[w]
                for a, b in zip(s, s[1:]):
                    pairs[(a, b)] += freq
            if not pairs:
                break
            # deterministic: highest count, then lowest pair, so a retrain on
            # the same corpus produces byte-identical merges
            best = min((p for p in pairs if pairs[p] == max(pairs.values())))
            if pairs[best] < 2:
                break
            merges.append(best)
            for w, s in seqs.items():
                if len(s) < 2:
                    continue
                out, i = [], 0
                while i < len(s):
                    if i < len(s) - 1 and (s[i], s[i + 1]) == best:
                        out.append(next_id)
                        i += 2
                    else:
                        out.append(s[i])
                        i += 1
                seqs[w] = out
            next_id += 1
            if verbose and step % 200 == 0:
                print(f"  merge {step}/{target_merges}  {best} x{pairs[best]}")

        return cls(merges, cfg)

    # -- encoding ----------------------------------------------------------
    def _merge_word(self, ids: list[int]) -> list[int]:
        while len(ids) >= 2:
            best, best_rank = None, None
            for i, pair in enumerate(zip(ids, ids[1:])):
                r = self._rank.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            new_id = BYTE_VOCAB + best_rank  # type: ignore[operator]
            ids = ids[:best] + [new_id] + ids[best + 2:]
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for w in _words(text, self.cfg.split_on_whitespace):
            out.extend(self._merge_word(list(w)))
        return out

    def decode(self, ids: Sequence[int]) -> str:
        inv = {v: k for k, v in self._specials.items()}
        parts: list[bytes] = []
        for i in ids:
            if i in inv:
                parts.append(inv[i].encode("utf-8"))
            else:
                parts.append(bytes(self._expand(i)))
        return b"".join(parts).decode("utf-8", errors="replace")

    def _expand(self, token: int) -> list[int]:
        if token < BYTE_VOCAB:
            return [token]
        a, b = self.merges[token - BYTE_VOCAB]
        return self._expand(a) + self._expand(b)

    # -- properties and evaluation ----------------------------------------
    @property
    def vocab_size(self) -> int:
        return BYTE_VOCAB + len(self.merges) + len(self.cfg.special_tokens)

    def fertility(self, texts: Iterable[str]) -> dict:
        """Tokens per whitespace word, and per character, on held-out text."""
        tok = words = chars = 0
        for t in texts:
            tok += len(self.encode(t))
            words += len(t.split())
            chars += len(t)
        return {
            "tokens": tok, "words": words, "characters": chars,
            "tokens_per_word": round(tok / words, 4) if words else None,
            "tokens_per_character": round(tok / chars, 4) if chars else None,
            "bytes_per_token": round(chars / tok, 4) if tok else None,
        }

    # -- persistence -------------------------------------------------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "schema": "project1.bpe.v1",
            "config": {
                "vocab_size": self.cfg.vocab_size,
                "special_tokens": list(self.cfg.special_tokens),
                "split_on_whitespace": self.cfg.split_on_whitespace,
            },
            "merges": [list(m) for m in self.merges],
            "effective_vocab_size": self.vocab_size,
        }, indent=2))

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        d = json.loads(path.read_text())
        if d.get("schema") != "project1.bpe.v1":
            raise ValueError(f"unexpected tokenizer schema {d.get('schema')!r}")
        c = d["config"]
        cfg = TokenizerConfig(vocab_size=c["vocab_size"],
                              special_tokens=tuple(c["special_tokens"]),
                              split_on_whitespace=c["split_on_whitespace"])
        return cls([tuple(m) for m in d["merges"]], cfg)
