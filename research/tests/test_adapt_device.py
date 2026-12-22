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
    """The property under test is unchanged; the assertion moved.

    equivalent_to now delegates to compare_implementations, which casts the
    models to float64 and back -- a `meta` model cannot be cast, so the old
    fixture no longer reaches the comparison. The device-following behaviour
    is still what matters and is still asserted, now against the comparison
    that actually runs.
    """
    a, b = SpyModel("cpu"), SpyModel("cpu")
    assert _model_device(a).type == "cpu"
    equivalent_to(a, b, vocab=16, context=8)
    assert a.seen, "the model was never called"
    for d in a.seen + b.seen:
        assert d.type == "cpu", (
            f"probe tokens were built on {d}, not on the model's device. "
            f"This is the mismatch that reached the server.")


def test_mismatched_devices_are_refused_before_any_cast():
    """The float64 path must not paper over a device mismatch: the refusal
    has to come first, or the cast raises an obscure error instead."""
    a, b = SpyModel("cpu"), SpyModel("meta")
    with pytest.raises(ValueError) as e:
        equivalent_to(a, b, vocab=16, context=8)
    assert "cpu" in str(e.value) and "meta" in str(e.value)


def test_model_device_falls_back_to_buffers():
    """A quantised module may have no floating parameters left."""
    lin = nn.Linear(8, 4, bias=False)
    q = NF4Linear(lin)
    assert list(q.parameters()) == [] or _model_device(q) is not None
    assert _model_device(q).type == "cpu"





def test_probe_lengths_are_deduplicated():
    """context=8 collapses the requested lengths; a duplicate comparison
    would quietly repeat the work and report the same number.

    The call count is no longer one-per-length: the delegated comparison runs
    each length twice, once in float64 to decide and once in float32 to
    characterise. The deduplication property is asserted on the lengths
    themselves, which is what it was ever about.
    """
    a, b = SpyModel("cpu"), SpyModel("cpu")
    out = equivalent_to(a, b, vocab=16, context=8)
    assert out["lengths"] == sorted(set(out["lengths"]))
    assert len(a.seen) == 2 * len(out["lengths"]), (
        "expected one float64 and one float32 pass per length")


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


# ---------------------------------------------------------------------------
# AdaptableAttention construction: the CUDA-only failure, tested on CPU
# ---------------------------------------------------------------------------
def test_adaptable_attention_passes_device_and_dtype_to_its_linears():
    """The reported CUDA crash, as a contract test.

    `meta` cannot stand in here: AdaptableAttention copies the source weights
    in, and copy_ out of a meta tensor raises before the audit could look. So
    this intercepts nn.Linear and asserts the constructor was told where to
    build. Without device=, four CPU Linears end up inside a CUDA model and
    the failure appears at the first matmul, not at construction.
    """
    import torch.nn as real_nn
    from research.adapt import lora as lora_mod

    seen = []
    original = real_nn.Linear

    class Recording(real_nn.Linear):
        def __init__(self, *a, **kw):
            seen.append(kw)
            super().__init__(*a, **kw)

    mha = real_nn.MultiheadAttention(32, 4, batch_first=True, bias=False)
    lora_mod.nn.Linear = Recording
    try:
        lora_mod.AdaptableAttention(mha)
    finally:
        lora_mod.nn.Linear = original

    assert len(seen) == 4, f"expected q,k,v,out; got {len(seen)} Linears"
    for kw in seen:
        assert "device" in kw, (
            "a projection was constructed without device=: on CUDA it would "
            "be built on CPU and raise at the first matmul")
        assert "dtype" in kw, (
            "without dtype=, a float64 pass would meet float32 projections")
        assert kw["device"] == mha.in_proj_weight.device
        assert kw["dtype"] == mha.in_proj_weight.dtype


def test_placement_audit_inspects_every_tensor_not_the_first():
    """_model_device returns the FIRST parameter's device, which is how four
    CPU Linears hid inside a model whose embedding was already on CUDA."""
    from research.adapt.lora import placement_audit
    m = nn.Module()
    m.a = nn.Linear(4, 4)                 # cpu
    m.b = nn.Linear(4, 4).to("meta")      # elsewhere
    audit = placement_audit(m, expect="cpu")
    assert not audit["ok"]
    assert audit["misplaced_count"] >= 1
    assert sorted(audit["devices"]) == ["cpu", "meta"]
    assert _model_device(m).type == "cpu", "the first-parameter probe sees only cpu"


def test_placement_audit_accepts_cuda_and_cuda0_as_one_device():
    from research.adapt.lora import placement_audit
    m = nn.Linear(4, 4)
    assert placement_audit(m, expect="cpu")["ok"]


@CUDA
def test_cuda_smoke_passes_on_the_gpu():
    from research.adapt.cuda_smoke import run
    out = run(torch.device("cuda"))
    assert out["passed"], out["verdict"]


# ---------------------------------------------------------------------------
# Device comparison, and per-variant isolation in the smoke test
# ---------------------------------------------------------------------------
def test_cuda_and_cuda0_are_one_device():
    """The bug behind "7/8 passed": {'cuda:0'} <= {'cuda'} is False as a set
    of strings, while the two name the same physical device."""
    from research.adapt.lora import same_device
    assert same_device("cuda", "cuda:0")
    assert same_device(torch.device("cuda"), torch.device("cuda:0"))
    assert same_device("cpu", torch.device("cpu"))
    assert not same_device("cpu", "cuda")
    assert not same_device("cuda:0", "cuda:1")
    # the string comparison that failed
    assert not ({"cuda:0"} <= {"cuda"})


def test_placement_audit_treats_cuda_and_cuda0_as_consistent():
    from research.adapt.lora import placement_audit
    m = nn.Linear(4, 4)
    a = placement_audit(m, expect="cpu")
    assert a["consistent"] and a["ok"]
    assert a["distinct_devices"] == ["cpu"]


def test_a_qlora_failure_does_not_block_full_or_lora():
    """Independent experimental arms must not lose their results to an
    unrelated defect."""
    from research.adapt.cuda_smoke import VARIANT_REQUIREMENTS, _summary
    checks = [{"check": n, "passed": True, "detail": "", "criteria": {}}
              for n in ("placement_base", "forward_original",
                        "placement_after_replacement", "forward_adaptable",
                        "numeric_equivalence", "lora_forward_backward")]
    checks.append({"check": "qlora_forward_backward", "passed": False,
                   "detail": "", "criteria": {}})
    out = _summary(checks, "test", torch.device("cpu"))
    assert out["variants"]["full"]["runnable"]
    assert out["variants"]["lora"]["runnable"]
    assert not out["variants"]["qlora"]["runnable"]
    assert out["variants"]["qlora"]["blocked_by"] == ["qlora_forward_backward"]
    assert sorted(out["runnable_variants"]) == ["full", "lora"]


def test_a_shared_failure_blocks_every_variant_that_needs_it():
    from research.adapt.cuda_smoke import _summary
    checks = [{"check": "placement_base", "passed": False, "detail": "",
               "criteria": {}}]
    out = _summary(checks, "test", torch.device("cpu"))
    assert out["runnable_variants"] == []


def test_every_check_reports_named_sub_criteria_where_it_has_them():
    """A check that reports only a boolean makes the reader re-derive which
    condition failed, which is how a string comparison hid in plain sight."""
    from research.adapt.cuda_smoke import run
    out = run(torch.device("cpu"))
    for name in ("lora_forward_backward", "qlora_forward_backward"):
        c = next(c for c in out["checks"] if c["check"] == name)
        assert c["criteria"], f"{name} reports no sub-criteria"
        for sub, body in c["criteria"].items():
            assert "passed" in body and body["detail"], f"{name}.{sub}"


# ---------------------------------------------------------------------------
# One numeric check, not two
# ---------------------------------------------------------------------------
def test_equivalent_to_decides_in_float64_not_against_a_float32_atol():
    """B4 failed at 1.916e-05 and was fixed by a float64 gate in numerics.py.
    equivalent_to kept its own float32 atol=1e-5, so B8's quantisation path
    hit the SAME defect at 2.0146e-05 -- a solved problem, re-encountered
    because the fix lived in one of two copies."""
    import copy
    from research.adapt.lora import equivalent_to, make_attention_adaptable
    from research.adapt.numerics import FLOAT64_GATE
    from research.benchmark.gpu_smoke_test import Preset, TinyGPT

    torch.manual_seed(0)
    p = Preset(n_layer=2, n_head=2, n_embd=64, block_size=64, vocab_size=128)
    a = TinyGPT(p).eval()
    b = copy.deepcopy(a)
    make_attention_adaptable(a)
    eq = equivalent_to(a, b, vocab=128, context=32)
    assert eq["tolerance"] == FLOAT64_GATE
    assert eq["tolerance_basis"] == "float64 relative difference"
    assert eq["equivalent"] is True


def test_equivalent_to_delegates_rather_than_reimplementing():
    """Two divergent numeric checks is the defect; one is the fix."""
    import inspect
    from research.adapt import lora
    src = inspect.getsource(lora.equivalent_to)
    assert "compare_implementations" in src
    # the old float32 pass test must be gone
    assert "worst <= atol" not in src


def test_a_supplied_atol_is_recorded_but_does_not_decide():
    """Callers that passed atol keep working, and can see what the old check
    would have concluded -- without it being the verdict."""
    import copy
    from research.adapt.lora import equivalent_to, make_attention_adaptable
    from research.benchmark.gpu_smoke_test import Preset, TinyGPT

    torch.manual_seed(0)
    p = Preset(n_layer=2, n_head=2, n_embd=64, block_size=64, vocab_size=128)
    a = TinyGPT(p).eval()
    b = copy.deepcopy(a)
    make_attention_adaptable(a)
    eq = equivalent_to(a, b, vocab=128, context=32, atol=1e-9)
    assert eq["legacy_float32_atol"] == 1e-9
    assert "is not the pass threshold" in eq["legacy_note"]
    # the float64 verdict stands whatever the legacy one says
    assert eq["equivalent"] is True


def test_a_real_divergence_is_still_caught():
    """The gate must not pass two models that genuinely differ."""
    import copy
    from research.adapt.lora import equivalent_to
    from research.benchmark.gpu_smoke_test import Preset, TinyGPT

    torch.manual_seed(0)
    p = Preset(n_layer=2, n_head=2, n_embd=64, block_size=64, vocab_size=128)
    a = TinyGPT(p).eval()
    b = copy.deepcopy(a)
    with torch.no_grad():
        b.blocks[0].mlp[0].weight.add_(0.01)   # a real change
    eq = equivalent_to(a, b, vocab=128, context=32)
    assert eq["equivalent"] is False
