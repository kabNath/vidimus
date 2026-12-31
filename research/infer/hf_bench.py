"""B8 v2: inference benchmark of the exported model through `transformers` (pre-registered in spec-conformance-agentic
docs/prereg/B8-v2-2026-12-31.md).

    python -m research.infer.hf_bench --export <hf_export dir> --data-dir <data> --out <file.json>

Why through the export: TinyGPT has no KV cache, so B8 v1 could not measure cached decoding. The export is a GPT-2 model whose
logits were checked against TinyGPT (`research/posttrain/check_export.py`: every tensor identical, test perplexity within 2e-4
nats), and `transformers` provides the cache and the 8-bit and 4-bit loaders.

Per variant (fp32, fp16, bf16, int8, nf4) x cache (on, off) x batch x prompt length:
  - time to first token (prefill of the prompt plus one sampled token), median of the repeats;
  - decode throughput over a fixed number of new tokens (min_new_tokens = max_new_tokens, greedy), tokens/s and ms/token;
  - prefill throughput, tokens/s;
  - peak allocated VRAM during generation, and the KV cache size computed from the geometry;
  - quality: mean NLL and perplexity on the same validation windows, paired against fp32 with a bootstrap interval.
Every timed region is bracketed by torch.cuda.synchronize(); each point has warm-up calls that are not recorded.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

VARIANTS = ("fp32", "fp16", "bf16", "int8", "nf4")


def kv_cache_bytes(n_layer: int, n_embd: int, batch: int, seq: int, bytes_per_value: int) -> int:
    """Keys and values for every layer: 2 x layers x batch x seq x d_model values."""
    return 2 * n_layer * batch * seq * n_embd * bytes_per_value


def load_variant(export: Path, variant: str):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if variant in ("fp32", "fp16", "bf16"):
        dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[variant]
        return AutoModelForCausalLM.from_pretrained(export, dtype=dtype).to("cuda").eval()
    q = (BitsAndBytesConfig(load_in_8bit=True) if variant == "int8" else
         BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16))
    return AutoModelForCausalLM.from_pretrained(export, quantization_config=q, device_map={"": 0}).eval()


def timed(fn, repeats: int, warmup: int) -> list[float]:
    import torch
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - t)
    return out


def bench_point(model, *, batch: int, length: int, new_tokens: int, cache: bool, repeats: int, warmup: int, vocab: int,
                seed: int = 0) -> dict:
    import torch
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (batch, length), generator=g).to("cuda")
    attn = torch.ones_like(ids)
    kw = {"attention_mask": attn, "do_sample": False, "use_cache": cache, "pad_token_id": 0}
    first = timed(lambda: model.generate(ids, max_new_tokens=1, min_new_tokens=1, **kw), repeats, warmup)
    torch.cuda.reset_peak_memory_stats()
    full = timed(lambda: model.generate(ids, max_new_tokens=new_tokens, min_new_tokens=new_tokens, **kw), repeats, warmup)
    peak = torch.cuda.max_memory_allocated()
    ttft, tot = statistics.median(first), statistics.median(full)
    decode = max(tot - ttft, 1e-9)
    return {"batch": batch, "prompt_length": length, "new_tokens": new_tokens, "kv_cache": cache,
            "ttft_ms_p50": round(ttft * 1e3, 3), "ttft_ms_range": [round(min(first) * 1e3, 3), round(max(first) * 1e3, 3)],
            "total_ms_p50": round(tot * 1e3, 3), "prefill_tokens_per_s": round(batch * length / ttft, 1),
            "decode_tokens_per_s": round(batch * (new_tokens - 1) / decode, 1),
            "decode_ms_per_token": round(decode * 1e3 / (new_tokens - 1), 3),
            "peak_allocated_gib": round(peak / 2**30, 3), "repeats": repeats, "warmup": warmup}


def window_nll(model, data_dir: Path, n_windows: int, length: int) -> np.ndarray:
    import torch
    arr = np.memmap(data_dir / "val-16384.bin", dtype=np.uint16, mode="r")
    out = []
    with torch.no_grad():
        for i in range(n_windows):
            x = torch.from_numpy(arr[i * length: i * length + length + 1].astype(np.int64)).unsqueeze(0).to("cuda")
            logits = model(x[:, :-1]).logits.float()
            out.append(float(torch.nn.functional.cross_entropy(logits[0], x[0, 1:])))
    return np.array(out)


def paired_ci(a: np.ndarray, b: np.ndarray, seed: int = 0, n: int = 10000) -> list[float]:
    d = b - a
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def main() -> int:
    import torch
    import transformers
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--lengths", type=int, nargs="+", default=[128, 512])
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--eval-windows", type=int, default=64)
    ap.add_argument("--eval-length", type=int, default=1024)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; results are never overwritten")
    cfg = json.loads((a.export / "config.json").read_text())
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "transformers": transformers.__version__,
           "geometry": {k: cfg.get(k) for k in ("n_layer", "n_embd", "n_head", "n_positions", "vocab_size")},
           "points": [], "quality": {}}
    nll = {}
    for v in a.variants:
        try:
            model = load_variant(a.export, v)
        except Exception as e:  # a loader that is unavailable is recorded, not hidden
            res["quality"][v] = {"error": f"{type(e).__name__}: {e}"[:300]}
            continue
        res["quality"][v] = {"parameter_bytes": int(model.get_memory_footprint())}
        nll[v] = window_nll(model, a.data_dir, a.eval_windows, a.eval_length)
        res["quality"][v].update({"mean_nll": float(nll[v].mean()), "perplexity": float(np.exp(nll[v].mean()))})
        bpv = {"fp32": 4}.get(v, 2)  # the cache is kept in the compute dtype: fp32, or 16-bit for the others
        for b in a.batches:
            for length in a.lengths:
                for cache in (True, False):
                    p = bench_point(model, batch=b, length=length, new_tokens=a.new_tokens, cache=cache,
                                    repeats=a.repeats, warmup=a.warmup, vocab=cfg["vocab_size"])
                    p.update({"variant": v, "kv_cache_bytes_at_end": kv_cache_bytes(cfg["n_layer"], cfg["n_embd"], b,
                                                                                   length + a.new_tokens, bpv) if cache else 0})
                    res["points"].append(p)
                    print(json.dumps(p))
        del model
        torch.cuda.empty_cache()
    if "fp32" in nll:
        for v, x in nll.items():
            if v != "fp32":
                res["quality"][v]["nll_increase_vs_fp32"] = float((x - nll["fp32"]).mean())
                res["quality"][v]["nll_increase_ci95"] = paired_ci(nll["fp32"], x)
    res["scope"] = ["one RTX 4090, one process, no other GPU job during the run",
                    "random token prompts: timing does not depend on content; quality uses real validation windows",
                    "no claim about task accuracy: quality is language-modelling NLL only"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
