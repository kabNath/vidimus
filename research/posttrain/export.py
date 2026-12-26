"""Post-training stage 6: export to Hugging Face Transformers + SafeTensors.

Why the logit check is the whole point
-------------------------------------
An export that loads without error and produces plausible text can still be
wrong. Two differences between TinyGPT and a default GPT-2 would each change
the numbers while leaving everything looking fine:

  ACTIVATION  TinyGPT uses nn.GELU, the exact erf form. GPT2Config defaults to
              activation_function="gelu_new", the tanh approximation. They
              agree to about 1e-3 per unit, which is invisible in a sample and
              fatal to a perplexity comparison. The export forces "gelu".

  LAYOUT      GPT-2 stores attention and MLP weights in Conv1D, which is
              (in, out); nn.Linear and nn.MultiheadAttention are (out, in).
              Every one of those tensors is transposed on the way out. A
              missed transpose on a square matrix (c_proj is d x d) loads
              silently and produces a model that is confidently wrong.

So `verify_logits` is not a formality: it is the only thing standing between a
clean-looking export and a model that answers differently from the one that
was trained and attested. It compares logits on real token sequences in float32
and reports the maximum absolute difference.

TinyGPT has no biases on its linear or attention projections; GPT-2 always has
them. They are exported as zeros, which is mathematically identical and keeps
the file loadable by stock `from_pretrained`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def gpt2_config(preset, *, vocab_size: int | None = None) -> dict:
    """A GPT2Config that matches TinyGPT exactly, as a plain dict."""
    return {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "vocab_size": vocab_size or preset.vocab_size,
        "n_positions": preset.block_size,
        "n_ctx": preset.block_size,
        "n_embd": preset.n_embd,
        "n_layer": preset.n_layer,
        "n_head": preset.n_head,
        "n_inner": 4 * preset.n_embd,
        # Exact erf GELU, NOT gelu_new. See the module docstring.
        "activation_function": "gelu",
        "resid_pdrop": 0.0,
        "embd_pdrop": 0.0,
        "attn_pdrop": 0.0,
        "layer_norm_epsilon": 1e-5,
        "initializer_range": 0.02,
        "scale_attn_weights": True,
        "scale_attn_by_inverse_layer_idx": False,
        "reorder_and_upcast_attn": False,
        "tie_word_embeddings": True,
        "bos_token_id": None,
        "eos_token_id": None,
        "torch_dtype": "float32",
    }


def convert_state_dict(model) -> dict[str, torch.Tensor]:
    """TinyGPT -> GPT2LMHeadModel tensor names and layouts."""
    sd: dict[str, torch.Tensor] = {}
    sd["transformer.wte.weight"] = model.tok.weight.detach().clone()
    sd["transformer.wpe.weight"] = model.pos.weight.detach().clone()

    for i, blk in enumerate(model.blocks):
        p = f"transformer.h.{i}"
        sd[f"{p}.ln_1.weight"] = blk.ln1.weight.detach().clone()
        sd[f"{p}.ln_1.bias"] = blk.ln1.bias.detach().clone()
        # Conv1D is (in, out); MultiheadAttention in_proj_weight is (3d, d).
        sd[f"{p}.attn.c_attn.weight"] = blk.attn.in_proj_weight.detach().t().contiguous()
        sd[f"{p}.attn.c_attn.bias"] = torch.zeros(
            blk.attn.in_proj_weight.shape[0], dtype=blk.attn.in_proj_weight.dtype)
        sd[f"{p}.attn.c_proj.weight"] = blk.attn.out_proj.weight.detach().t().contiguous()
        sd[f"{p}.attn.c_proj.bias"] = torch.zeros(
            blk.attn.out_proj.weight.shape[0],
            dtype=blk.attn.out_proj.weight.dtype)
        sd[f"{p}.ln_2.weight"] = blk.ln2.weight.detach().clone()
        sd[f"{p}.ln_2.bias"] = blk.ln2.bias.detach().clone()
        sd[f"{p}.mlp.c_fc.weight"] = blk.mlp[0].weight.detach().t().contiguous()
        sd[f"{p}.mlp.c_fc.bias"] = torch.zeros(blk.mlp[0].weight.shape[0],
                                               dtype=blk.mlp[0].weight.dtype)
        sd[f"{p}.mlp.c_proj.weight"] = blk.mlp[2].weight.detach().t().contiguous()
        sd[f"{p}.mlp.c_proj.bias"] = torch.zeros(blk.mlp[2].weight.shape[0],
                                                 dtype=blk.mlp[2].weight.dtype)

    sd["transformer.ln_f.weight"] = model.ln_f.weight.detach().clone()
    sd["transformer.ln_f.bias"] = model.ln_f.bias.detach().clone()
    # Head is tied to wte; GPT2LMHeadModel ties it back on load.
    sd["lm_head.weight"] = model.tok.weight.detach().clone()
    return sd


def export_model(model, preset, out_dir: Path, *,
                 tokenizer_path: Path | None = None,
                 vocab_size: int | None = None) -> dict:
    """Write config.json, model.safetensors and the tokenizer."""
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = gpt2_config(preset, vocab_size=vocab_size)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    sd = convert_state_dict(model)
    sd = {k: v.to(torch.float32).contiguous() for k, v in sd.items()}
    # lm_head.weight and transformer.wte.weight are the same tensor; safetensors
    # refuses shared storage, so the head is dropped and tie_word_embeddings
    # rebuilds it on load.
    shared = sd.pop("lm_head.weight")
    assert torch.equal(shared, sd["transformer.wte.weight"])
    save_file(sd, str(out_dir / "model.safetensors"),
              metadata={"format": "pt"})

    copied_tokenizer = None
    if tokenizer_path is not None and Path(tokenizer_path).exists():
        copied_tokenizer = out_dir / "tokenizer.json"
        copied_tokenizer.write_bytes(Path(tokenizer_path).read_bytes())

    return {
        "out_dir": str(out_dir),
        "config": str(out_dir / "config.json"),
        "weights": str(out_dir / "model.safetensors"),
        "weights_bytes": (out_dir / "model.safetensors").stat().st_size,
        "tensors": len(sd),
        "tokenizer": str(copied_tokenizer) if copied_tokenizer else None,
        "lm_head_tied": True,
        "note": ("lm_head.weight is not stored: it is tied to "
                 "transformer.wte.weight and rebuilt on load. Biases are "
                 "zeros because TinyGPT has none."),
    }


def verify_logits(model, out_dir: Path, *, token_ids: list[int],
                  context: int, atol: float = 1e-4) -> dict:
    """Compare the original and the reloaded export on real token sequences.

    float32 on CPU both sides: a bf16 comparison would hide a real divergence
    behind its own rounding, and the question here is whether the export is
    the same function, not whether it is fast.
    """
    from transformers import GPT2LMHeadModel

    model = model.to("cpu").float().eval()
    hf = GPT2LMHeadModel.from_pretrained(str(out_dir), dtype=torch.float32).eval()

    n = min(len(token_ids), context)
    seqs = [token_ids[:n]]
    if len(token_ids) > context + 8:
        seqs.append(token_ids[context: context + n])
    seqs.append(token_ids[:8])                   # a short one too

    worst = 0.0
    per_seq = []
    with torch.no_grad():
        for ids in seqs:
            x = torch.tensor([ids], dtype=torch.long)
            a = model.logits(x).float()
            b = hf(x).logits.float()
            d = float((a - b).abs().max())
            rel = d / max(1e-9, float(a.abs().max()))
            worst = max(worst, d)
            per_seq.append({"length": len(ids), "max_abs_diff": d,
                            "relative": rel,
                            "argmax_agrees": bool(
                                torch.equal(a.argmax(-1), b.argmax(-1)))})

    hf_params = sum(p.numel() for p in hf.parameters())
    orig_params = sum(p.numel() for p in model.parameters())
    # GPT-2 always carries biases on c_attn, c_proj, c_fc and the second
    # c_proj; TinyGPT has none, so the export has strictly more parameters by
    # exactly those zero vectors. Checking the difference EQUALS that count is
    # stronger than checking the totals match, which they cannot: an unexpected
    # difference would mean a tensor is the wrong shape.
    d, L = model.p.n_embd, model.p.n_layer
    expected_bias = L * (3 * d + d + 4 * d + d)
    bias_delta = hf_params - orig_params
    bias_sum = sum(float(p.detach().abs().sum()) for n, p in hf.named_parameters()
                   if n.endswith(".bias") and "ln_" not in n)
    return {
        "parameter_difference": bias_delta,
        "expected_bias_parameters": expected_bias,
        "difference_is_exactly_the_zero_biases": bias_delta == expected_bias,
        "sum_of_abs_added_biases": bias_sum,
        "added_biases_are_all_zero": bias_sum == 0.0,
        "max_abs_logit_diff": worst,
        "tolerance": atol,
        "match": worst <= atol,
        "per_sequence": per_seq,
        "argmax_agrees_everywhere": all(s["argmax_agrees"] for s in per_seq),
        "original_parameters": orig_params,
        "exported_parameters": hf_params,
        "dtype": "float32 on CPU, both sides",
        "what_a_failure_would_mean": (
            "a missed transpose, a bias that is not zero, or an activation "
            "mismatch (gelu vs gelu_new). The export would load and generate "
            "plausible text while answering differently from the attested "
            "model."),
    }
