"""Device placement in the adaptation code.

Why these tests exist
---------------------
`equivalent_to` built its probe tokens on CPU while the caller had already
moved both models to CUDA. Every CPU test passed; the mismatch raised the
first time the pipeline ran on the server. The same defect was present in two
more places that would have fired moments later: LoRA's adapter parameters
were allocated on CPU and grafted into a CUDA model, and NF4's padding block
was concatenated onto a possibly-CUDA weight.

A test that only runs under CUDA would not have caught any of them on this
machine. So the first test here uses the `meta` device as a stand-in: a model
whose parameters live on a device that is not CPU, with a spy recording the
device of whatever tensor it receives. If the code stops moving inputs to the
model's device, the spy sees `cpu` and the test fails -- on any machine, GPU
or not. The CUDA tests below are the real thing, and skip where there is no
GPU.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from research.adapt.lora import (LoRALinear, NF4Linear, _model_device,
                                 apply_lora, equivalent_to,
                                 make_attention_adaptable)

CUDA = pytest.mark.skipif(not torch.cuda.is_available(),
                          reason="no CUDA device on this machine")


class SpyModel(nn.Module):
    """Records the device of the tensor passed to logits()."""

    def __init__(self, device, vocab=16):
        super().__init__()
        self.lin = nn.Linear(4, vocab, bias=False)
        self.lin.to(device)
        self.seen: list[torch.device] = []
        self.vocab = vocab

    def logits(self, x):
        self.seen.append(x.device)
        # Shape only; meta tensors carry no data, which is fine here because
        # the assertion is about placement, not values.
        return torch.zeros(x.shape[0], x.shape[1], self.vocab,
                           device="cpu")


# ---------------------------------------------------------------------------
# The regression, catchable without a GPU
# ---------------------------------------------------------------------------
def test_probe_tokens_follow_the_model_device_without_cuda():
    """Uses `meta` so the assertion is meaningful on a CPU-only machine."""
    a, b = SpyModel("meta"), SpyModel("meta")
    assert _model_device(a).type == "meta"
    equivalent_to(a, b, vocab=16, context=8)
    assert a.seen, "the model was never called"
    for d in a.seen + b.seen:
        assert d.type == "meta", (
            f"probe tokens were built on {d}, not on the model's device. "
            f"This is the mismatch that reached the server.")


def test_model_device_falls_back_to_buffers():
    """A quantised module may have no floating parameters left."""
    lin = nn.Linear(8, 4, bias=False)
    q = NF4Linear(lin)
    assert list(q.parameters()) == [] or _model_device(q) is not None
    assert _model_device(q).type == "cpu"


def test_mismatched_models_are_refused_not_silently_moved():
    a, b = SpyModel("cpu"), SpyModel("meta")
    with pytest.raises(ValueError, match="different devices"):
        equivalent_to(a, b, vocab=16, context=8)


def test_probe_lengths_are_deduplicated():
    """context=8 collapses the three lengths to one; a duplicate comparison
    would quietly triple the work and report the same number."""
    a, b = SpyModel("cpu"), SpyModel("cpu")
    out = equivalent_to(a, b, vocab=16, context=8)
    assert out["lengths"] == sorted(set(out["lengths"]))
    assert len(a.seen) == len(out["lengths"])


def test_result_records_the_device_it_ran_on():
    a, b = SpyModel("cpu"), SpyModel("cpu")
    assert equivalent_to(a, b, vocab=16, context=8)["device"] == "cpu"


# ---------------------------------------------------------------------------
# Adapter construction places parameters on the base's device
# ---------------------------------------------------------------------------
def test_lora_parameters_land_on_the_base_device_meta():
    base = nn.Linear(8, 4, bias=False).to("meta")
    w = LoRALinear(base, r=2, alpha=4)
    assert w.lora_A.device.type == "meta"
    assert w.lora_B.device.type == "meta"


@CUDA
def test_lora_parameters_land_on_cuda():
    base = nn.Linear(8, 4, bias=False).cuda()
    w = LoRALinear(base, r=2, alpha=4)
    assert w.lora_A.is_cuda and w.lora_B.is_cuda


@CUDA
def test_apply_lora_on_a_cuda_model_runs_a_forward():
    """The end-to-end shape of the bug: adapt a model already on CUDA."""
    import importlib.util
    import sys
    from pathlib import Path
    bench = Path(__file__).resolve().parents[1] / "benchmark" / "gpu_smoke_test.py"
    spec = importlib.util.spec_from_file_location("gpu_smoke_test", bench)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    preset = mod.Preset(n_layer=2, n_head=2, n_embd=64, block_size=32,
                        vocab_size=128)
    model = mod.TinyGPT(preset).cuda().eval()
    import copy
    ref = copy.deepcopy(model)
    make_attention_adaptable(model)
    eq = equivalent_to(ref, model, vocab=128, context=32)
    assert eq["equivalent"], eq
    assert eq["device"].startswith("cuda")

    apply_lora(model, r=4, alpha=8)
    x = torch.randint(0, 128, (2, 16), device="cuda")
    with torch.no_grad():
        model.logits(x)          # must not raise a device mismatch


@CUDA
def test_qlora_on_a_cuda_model_runs_a_forward():
    base = nn.Linear(64, 64, bias=False).cuda()
    q = NF4Linear(base)
    x = torch.randn(2, 64, device="cuda")
    with torch.no_grad():
        out = q(x)
    assert out.is_cuda and out.shape == (2, 64)


@CUDA
def test_nf4_quantisation_error_is_the_same_on_cpu_and_cuda():
    """A device-dependent quantiser would make results incomparable."""
    torch.manual_seed(0)
    lin = nn.Linear(128, 64, bias=False)
    qc = NF4Linear(lin)
    qg = NF4Linear(lin.cuda())
    ec = (lin.cpu().weight - qc.dequantise()).abs().max()
    eg = (lin.cuda().weight - qg.dequantise()).abs().max().cpu()
    assert torch.allclose(ec, eg, atol=1e-6), (ec.item(), eg.item())
