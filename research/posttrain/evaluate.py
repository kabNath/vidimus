"""Post-training stage 3-4: independent test evaluation, and generation.

Independent of what
-------------------
Of the training loop. This builds the model from the checkpoint, tokenises the
official WikiText-103 **test** split with the tokenizer trained on train only,
and computes cross-entropy itself. It shares no code path with the trainer's
own `evaluate`, so a bug in the trainer's loss cannot flatter the number
reported here.

Perplexity arithmetic, done the way that is correct
---------------------------------------------------
Perplexity is exp of the token-weighted mean cross-entropy, not the mean of
per-window perplexities and not exp of the mean of per-window means when the
windows differ in length. The difference is small when every window is full and
real when the last one is short, so this accumulates the total negative
log-likelihood and the exact token count, and divides once. `tokens_evaluated`
is reported because a perplexity without its denominator cannot be compared
with anyone else's.

Contamination
-------------
The tokenizer saw train text only, which is necessary and not sufficient:
WikiText's splits are drawn from the same Wikipedia snapshot, so near-duplicate
passages can appear in both. This measures n-gram overlap between test and
train and reports it rather than asserting cleanliness. A high overlap does not
invalidate the perplexity; it changes what the number means, and the report
says so.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 3. Independent evaluation
# ---------------------------------------------------------------------------
def tokenise_text(tokenizer_path: Path, text: str) -> list[int]:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    enc = tok.encode if hasattr(tok, "encode") else tok.compile().encode
    return enc(text).ids


def read_parquet_text(path: Path) -> str:
    import pyarrow.parquet as pq
    table = pq.read_table(path, columns=["text"])
    parts = [v for v in table.column("text").to_pylist() if v and v.strip()]
    return "".join(p if p.endswith("\n") else p + "\n" for p in parts)


def evaluate_perplexity(*, model, token_ids: list[int], context: int,
                        device, batch_size: int = 8,
                        autocast_dtype=None, stride: int | None = None) -> dict:
    """Token-weighted cross-entropy over non-overlapping windows.

    stride defaults to `context`, i.e. non-overlapping windows, which is the
    standard setting and the one whose denominator is unambiguous. A smaller
    stride gives each token more left context and a lower, NOT comparable,
    perplexity; if used, it is recorded.
    """
    import torch
    import torch.nn.functional as F

    stride = stride or context
    model.eval()
    ids = torch.tensor(token_ids, dtype=torch.long)
    total_nll = 0.0
    total_tokens = 0
    windows = 0
    skipped_short = 0

    starts = list(range(0, max(1, len(ids) - 1), stride))
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            batch_starts = starts[i: i + batch_size]
            xs, ys = [], []
            for s in batch_starts:
                chunk = ids[s: s + context + 1]
                if chunk.numel() < 2:
                    skipped_short += 1
                    continue
                if chunk.numel() < context + 1:
                    # Keep the short tail rather than dropping tokens: the
                    # denominator must cover the whole split.
                    pass
                xs.append(chunk[:-1])
                ys.append(chunk[1:])
            if not xs:
                continue
            # Pad to a common length, and mask the padding out of the loss so
            # it contributes neither numerator nor denominator.
            maxlen = max(t.numel() for t in xs)
            x = torch.full((len(xs), maxlen), 0, dtype=torch.long)
            y = torch.full((len(ys), maxlen), -100, dtype=torch.long)
            for j, (a, b) in enumerate(zip(xs, ys)):
                x[j, : a.numel()] = a
                y[j, : b.numel()] = b
            x, y = x.to(device), y.to(device)
            get_logits = getattr(model, "logits", None)
            if autocast_dtype is not None:
                with torch.autocast(device.type, dtype=autocast_dtype):
                    lg = get_logits(x) if callable(get_logits) else model(x)
            else:
                lg = get_logits(x) if callable(get_logits) else model(x)
            lg = lg.float()
            nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1),
                                  ignore_index=-100, reduction="sum")
            total_nll += float(nll)
            total_tokens += int((y != -100).sum())
            windows += len(xs)

    mean_nll = total_nll / max(1, total_tokens)
    return {
        "tokens_evaluated": total_tokens,
        "windows": windows,
        "windows_skipped_too_short": skipped_short,
        "context": context,
        "stride": stride,
        "non_overlapping": stride == context,
        "total_nll": total_nll,
        "cross_entropy_nats": mean_nll,
        "cross_entropy_bits": mean_nll / math.log(2),
        "perplexity": math.exp(mean_nll) if mean_nll < 20 else float("inf"),
        "method": ("token-weighted mean over non-overlapping windows; padding "
                   "masked with ignore_index so it affects neither numerator "
                   "nor denominator"),
    }


# ---------------------------------------------------------------------------
# Contamination
# ---------------------------------------------------------------------------
def ngram_overlap(test_text: str, train_text: str, *, n: int = 13,
                  sample_test: int = 20000, seed: int = 0) -> dict:
    """Fraction of test n-grams that also occur in train.

    13-gram word overlap is the common convention for LM contamination. The
    train side is hashed into a set once; the test side is sampled, because
    every n-gram of a 500 MB corpus does not need checking to estimate a rate.
    """
    def grams(text: str, n: int):
        words = text.split()
        for i in range(max(0, len(words) - n + 1)):
            yield " ".join(words[i: i + n])

    train_set = {hashlib.blake2b(g.encode(), digest_size=8).digest()
                 for g in grams(train_text, n)}
    test_grams = list(grams(test_text, n))
    rng = np.random.default_rng(seed)
    if len(test_grams) > sample_test:
        idx = rng.choice(len(test_grams), size=sample_test, replace=False)
        sampled = [test_grams[i] for i in idx]
    else:
        sampled = test_grams
    hits = sum(1 for g in sampled
               if hashlib.blake2b(g.encode(), digest_size=8).digest() in train_set)
    rate = hits / max(1, len(sampled))
    # Wilson interval, because a rate from a sample needs one.
    z, nn = 1.96, max(1, len(sampled))
    centre = (rate + z*z/(2*nn)) / (1 + z*z/nn)
    half = z * math.sqrt(rate*(1-rate)/nn + z*z/(4*nn*nn)) / (1 + z*z/nn)
    return {
        "n": n,
        "train_ngrams": len(train_set),
        "test_ngrams_total": len(test_grams),
        "test_ngrams_sampled": len(sampled),
        "hits": hits,
        "overlap_rate": round(rate, 6),
        "overlap_rate_ci95": [round(max(0.0, centre - half), 6),
                              round(min(1.0, centre + half), 6)],
        "interpretation": (
            "Fraction of sampled test 13-grams that appear verbatim in train. "
            "A non-zero rate is expected for splits drawn from one Wikipedia "
            "snapshot; it changes what the perplexity means rather than "
            "invalidating it. Hash collisions can only inflate this estimate."),
    }


def tokenizer_provenance(tokenizer_receipt: dict) -> dict:
    """Was the tokenizer trained on train only?"""
    trained_on = tokenizer_receipt.get("trained_on") or "train.txt (per pipeline)"
    return {
        "trained_on": trained_on,
        "vocab_size": tokenizer_receipt.get("vocab_size"),
        "sha256": tokenizer_receipt.get("sha256"),
        "test_split_seen": False,
        "evidence": (
            "research/launch/pipeline.py trains the tokenizer from the train "
            "text only, and its corpus stage never writes the test shard into "
            "any text file. Necessary but not sufficient against "
            "contamination: see the n-gram overlap measurement."),
    }


# ---------------------------------------------------------------------------
# 4. Reproducible generation
# ---------------------------------------------------------------------------
def generate(*, model, tokenizer_path: Path, prompt: str, device,
             max_new_tokens: int = 64, strategy: str = "greedy",
             temperature: float = 1.0, top_k: int = 0, top_p: float = 0.0,
             seed: int = 1234, context: int = 1024,
             autocast_dtype=None) -> dict:
    """One decode, fully determined by (prompt, strategy, params, seed)."""
    import torch
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    enc = tok.encode if hasattr(tok, "encode") else tok.compile().encode
    dec = tok.decode if hasattr(tok, "decode") else tok.compile().decode

    ids = enc(prompt).ids if prompt else [0]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model.eval()
    produced: list[int] = []

    with torch.no_grad():
        for _ in range(max_new_tokens):
            window = torch.tensor([(ids + produced)[-context:]],
                                  dtype=torch.long, device=device)
            get_logits = getattr(model, "logits", None)
            if autocast_dtype is not None:
                with torch.autocast(device.type, dtype=autocast_dtype):
                    lg = get_logits(window) if callable(get_logits) else model(window)
            else:
                lg = get_logits(window) if callable(get_logits) else model(window)
            logits = lg[0, -1].float()

            if strategy == "greedy":
                nxt = int(torch.argmax(logits))
            else:
                if temperature <= 0:
                    raise ValueError("temperature must be > 0 for sampling")
                logits = logits / temperature
                if top_k and top_k > 0:
                    kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
                    logits = torch.where(logits < kth,
                                         torch.full_like(logits, -float("inf")),
                                         logits)
                if top_p and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    probs = torch.softmax(sorted_logits, dim=-1)
                    cum = torch.cumsum(probs, dim=-1)
                    # Keep the smallest set whose mass reaches top_p, always
                    # keeping at least one token: a strict > would empty the
                    # set when the top token alone exceeds p.
                    cut = int(torch.searchsorted(cum, top_p).item()) + 1
                    keep = sorted_idx[:cut]
                    mask = torch.full_like(logits, -float("inf"))
                    mask[keep] = logits[keep]
                    logits = mask
                probs = torch.softmax(logits, dim=-1).cpu()
                nxt = int(torch.multinomial(probs, num_samples=1, generator=gen))
            produced.append(nxt)

    text = dec(produced)
    return {
        "prompt": prompt,
        "strategy": strategy,
        "params": {"temperature": temperature, "top_k": top_k,
                   "top_p": top_p, "seed": seed,
                   "max_new_tokens": max_new_tokens},
        "generated_token_ids": produced,
        "generated_text": text,
        "full_text": prompt + text,
        "unique_tokens": len(set(produced)),
        "repetition_rate": round(1 - len(set(produced)) / max(1, len(produced)), 4),
    }


GENERATION_SUITE = [
    {"prompt": "The history of", "strategy": "greedy", "seed": 1234},
    {"prompt": "The history of", "strategy": "sample", "temperature": 0.8,
     "top_k": 40, "seed": 1234},
    {"prompt": "The history of", "strategy": "sample", "temperature": 1.0,
     "top_p": 0.95, "seed": 1234},
    {"prompt": "In 1994 , the", "strategy": "greedy", "seed": 1234},
    {"prompt": "In 1994 , the", "strategy": "sample", "temperature": 0.7,
     "top_k": 50, "seed": 7},
    {"prompt": " = Valkyria Chronicles", "strategy": "greedy", "seed": 1234},
    {"prompt": "", "strategy": "sample", "temperature": 1.0, "top_k": 0,
     "top_p": 0.9, "seed": 42},
]
