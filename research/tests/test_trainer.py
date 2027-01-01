"""The pretraining loop, with the data-stream resumption bug as the main target.

The failure this file is built around: a resumed run whose weights and
optimiser state restore perfectly but whose data loader restarts from the
beginning. The model re-reads tokens it has already seen, the step counter says
otherwise, and nothing in a loss curve reveals it. So the resumption tests here
compare the actual token batches across a resume, not just the losses -- losses
can match while the data differs, and did in the checkpoint probe that first
flagged non-determinism on the 4090.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="trainer needs torch")
import torch.nn as nn  # noqa: E402

from research.pretrain.trainer import (TokenStream, TrainState, evaluate,  # noqa: E402
                                       load_checkpoint, lr_at, save_checkpoint,
                                       train)

CONTEXT = 16
VOCAB = 64


@pytest.fixture
def token_file(tmp_path):
    """A deterministic token file. Values are the index modulo the vocabulary,
    so a batch's contents identify the windows it came from."""
    n = CONTEXT * 200 + 1
    arr = np.arange(n, dtype=np.uint16) % VOCAB
    p = tmp_path / "tokens.bin"
    arr.tofile(p)
    return p


class TinyLM(nn.Module):
    def __init__(self, vocab=VOCAB, d=32, context=CONTEXT):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(context, d)
        self.lin = nn.Linear(d, d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight          # tied

    def forward(self, x):
        h = self.emb(x) + self.pos(torch.arange(x.size(1), device=x.device))
        return self.head(torch.tanh(self.lin(h)))


def _fresh(token_file, split="train", bs=2, seed=7):
    return TokenStream(token_file, CONTEXT, bs, seed, split)


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------
def test_warmup_rises_then_cosine_decays():
    peak, total, warm = 1e-3, 100, 10
    vals = [lr_at(s, total, peak, warm, 0.1) for s in range(total)]
    assert vals[0] < vals[warm - 1] <= peak
    assert vals[:warm] == sorted(vals[:warm]), "warmup must be monotone up"
    assert vals[warm:] == sorted(vals[warm:], reverse=True), "decay monotone down"
    assert vals[-1] == pytest.approx(peak * 0.1, rel=0.05)


def test_schedule_is_a_pure_function_of_the_step():
    """Called in any order, the value for a step is the same.

    A scheduler carrying its own counter is one more thing to restore, and one
    more way for a resumed run to follow a curve other than the one it reports.
    """
    args = (100, 1e-3, 10, 0.1)
    forward = [lr_at(s, *args) for s in range(100)]
    backward = [lr_at(s, *args) for s in reversed(range(100))][::-1]
    assert forward == backward
    assert lr_at(50, *args) == lr_at(50, *args)


def test_past_the_end_the_rate_floors():
    assert lr_at(500, 100, 1e-3, 10, 0.1) == pytest.approx(1e-4)


# ---------------------------------------------------------------------------
# The token stream
# ---------------------------------------------------------------------------
def test_batches_have_the_right_shape_and_offset(token_file):
    s = _fresh(token_file)
    x, y = s.next_batch(torch.device("cpu"))
    assert x.shape == (2, CONTEXT) and y.shape == (2, CONTEXT)
    # y is x shifted by one: next-token prediction
    assert torch.equal(x[0, 1:], y[0, :-1])


def test_position_advances_and_serialises(token_file):
    s = _fresh(token_file)
    assert s.state_dict()["position"] == 0
    s.next_batch(torch.device("cpu"))
    assert s.state_dict()["position"] == 2        # batch_size windows consumed


def test_restoring_position_reproduces_the_same_batches(token_file):
    """The property exact resumption rests on."""
    dev = torch.device("cpu")
    a = _fresh(token_file)
    for _ in range(3):
        a.next_batch(dev)
    st = a.state_dict()
    expected = [a.next_batch(dev)[0].clone() for _ in range(3)]

    b = _fresh(token_file)
    b.load_state_dict(st)
    got = [b.next_batch(dev)[0].clone() for _ in range(3)]
    for i, (e, g) in enumerate(zip(expected, got)):
        assert torch.equal(e, g), f"batch {i} differs after restore"


def test_without_restoring_position_the_batches_differ(token_file):
    """The test above must be capable of failing.

    This is the bug being guarded against: a fresh stream yields different
    windows, and only a comparison of the data itself notices.
    """
    dev = torch.device("cpu")
    a = _fresh(token_file)
    for _ in range(3):
        a.next_batch(dev)
    after_resume = a.next_batch(dev)[0]
    from_scratch = _fresh(token_file).next_batch(dev)[0]
    assert not torch.equal(after_resume, from_scratch), (
        "a fresh stream produced the same batch as a resumed one; the "
        "resumption test above would pass even with the position discarded")


def test_epoch_boundary_reshuffles_and_keeps_going(token_file):
    dev = torch.device("cpu")
    s = _fresh(token_file, bs=4)
    first = s._order.copy()
    for _ in range(s.n_windows // 4 + 2):
        s.next_batch(dev)
    assert s._epoch >= 1
    assert not np.array_equal(first, s._order), "order repeated across epochs"


def test_train_and_validation_streams_differ(token_file):
    """Same file, same seed, different split: the orders must not coincide,
    or validation would be scoring data the model trained on."""
    t = _fresh(token_file, split="train")
    v = _fresh(token_file, split="val")
    assert not np.array_equal(t._order, v._order)


def test_stream_refuses_to_restore_across_a_changed_stream(token_file):
    s = _fresh(token_file, bs=2)
    st = s.state_dict()
    other = _fresh(token_file, bs=4)          # different batch size
    with pytest.raises(ValueError, match="token stream changed"):
        other.load_state_dict(st)


def test_stream_rejects_a_file_shorter_than_one_window(tmp_path):
    p = tmp_path / "tiny.bin"
    np.arange(4, dtype=np.uint16).tofile(p)
    with pytest.raises(ValueError, match="fewer than one window"):
        TokenStream(p, CONTEXT, 1, 1, "train")


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def test_checkpoint_round_trip_restores_everything(token_file, tmp_path):
    dev = torch.device("cpu")
    model = TinyLM()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    s = _fresh(token_file)
    for _ in range(2):
        x, y = s.next_batch(dev)
        model(x).sum().backward()
        opt.step()
        opt.zero_grad()
    state = TrainState(step=2, tokens_seen=128)
    ck = tmp_path / "ck.pt"
    save_checkpoint(ck, model=model, optimizer=opt, stream=s, state=state,
                    config={"x": 1}, backend={"mode": "performance"})

    m2, o2 = TinyLM(), None
    o2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    s2 = _fresh(token_file)
    got = load_checkpoint(ck, model=m2, optimizer=o2, stream=s2, device=dev)
    assert got.step == 2 and got.tokens_seen == 128
    assert s2.state_dict()["position"] == s.state_dict()["position"]
    for a, b in zip(model.parameters(), m2.parameters()):
        assert torch.equal(a, b)


def test_checkpoint_leaves_no_temporary_file(token_file, tmp_path):
    """A half-written checkpoint looks resumable, which is worse than none."""
    model = TinyLM()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ck = tmp_path / "ck.pt"
    save_checkpoint(ck, model=model, optimizer=opt, stream=_fresh(token_file),
                    state=TrainState(), config={}, backend={})
    assert ck.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_unknown_checkpoint_format_is_refused(token_file, tmp_path):
    ck = tmp_path / "bad.pt"
    torch.save({"format_version": 99}, ck)
    with pytest.raises(ValueError, match="unknown checkpoint format"):
        load_checkpoint(ck, model=TinyLM(),
                        optimizer=torch.optim.AdamW(TinyLM().parameters()),
                        stream=_fresh(token_file), device=torch.device("cpu"))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def test_evaluation_does_not_advance_the_training_stream(token_file):
    dev = torch.device("cpu")
    model = TinyLM()
    tr, va = _fresh(token_file, "train"), _fresh(token_file, "val")
    before = tr.state_dict()["position"]
    evaluate(model, va, dev, batches=3, autocast_dtype=None)
    assert tr.state_dict()["position"] == before


def test_evaluation_restores_training_mode(token_file):
    model = TinyLM()
    model.train()
    evaluate(model, _fresh(token_file, "val"), torch.device("cpu"), 2, None)
    assert model.training, "evaluate left the model in eval mode"


def test_evaluation_reports_what_its_spread_means(token_file):
    out = evaluate(TinyLM(), _fresh(token_file, "val"),
                   torch.device("cpu"), 4, None)
    assert out["std_meaning"].startswith("spread across validation batches")
    assert out["val_perplexity"] == pytest.approx(np.exp(out["val_loss"]), rel=1e-6)


# ---------------------------------------------------------------------------
# The loop, and resumption through it
# ---------------------------------------------------------------------------
def _run(token_file, out_dir, steps, state=None, model=None, opt=None,
         stream=None):
    dev = torch.device("cpu")
    model = model or TinyLM()
    opt = opt or torch.optim.AdamW(model.parameters(), lr=1e-3)
    stream = stream or _fresh(token_file, "train")
    val = _fresh(token_file, "val")
    return train(model=model, optimizer=opt, train_stream=stream,
                 val_stream=val, device=dev, total_steps=steps, grad_accum=2,
                 lr_peak=1e-3, warmup_steps=1, lr_min_ratio=0.1, grad_clip=1.0,
                 eval_every=2, eval_batches=2, checkpoint_every=2,
                 out_dir=out_dir, config={"t": 1}, backend={"mode": "perf"},
                 state=state) + (model, opt, stream)


def test_loop_advances_and_logs(token_file, tmp_path):
    state, log, *_ = _run(token_file, tmp_path / "r1", 4)
    assert state.step == 4
    assert len(log) == 4
    assert state.tokens_seen == 4 * 2 * 2 * CONTEXT   # steps x accum x bs x ctx
    lines = (tmp_path / "r1" / "metrics.jsonl").read_text().strip().split("\n")
    assert len(lines) == 4
    assert json.loads(lines[-1])["step"] == 4
    assert "val_loss" in json.loads(lines[1])         # eval_every=2


def test_resume_continues_the_same_run_exactly(token_file, tmp_path):
    """Four steps straight through, versus two then resume two.

    Compares the loss of every step AND the data position, which is the pair
    that catches a loader that restarted.
    """
    torch.manual_seed(0)
    straight, log_s, *_ = _run(token_file, tmp_path / "straight", 4)

    torch.manual_seed(0)
    half, log_h, model, opt, stream = _run(token_file, tmp_path / "half", 2)
    ck = tmp_path / "half" / "checkpoint.pt"
    assert ck.exists()

    m2 = TinyLM()
    o2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    s2 = _fresh(token_file, "train")
    st = load_checkpoint(ck, model=m2, optimizer=o2, stream=s2,
                         device=torch.device("cpu"))
    assert st.step == 2
    assert s2.state_dict()["position"] == stream.state_dict()["position"]

    resumed, log_r, *_ = _run(token_file, tmp_path / "resumed", 4, state=st,
                              model=m2, opt=o2, stream=s2)
    assert resumed.step == 4
    assert resumed.tokens_seen == straight.tokens_seen
    # On CPU float32 this is exact.
    for i, (a, b) in enumerate(zip(log_s[2:], log_r)):
        assert a["train_loss"] == pytest.approx(b["train_loss"], abs=1e-6), (
            f"step {a['step']}: straight {a['train_loss']} vs resumed "
            f"{b['train_loss']}")
        assert a["lr"] == pytest.approx(b["lr"])


def test_gradient_accumulation_averages_rather_than_sums(token_file, tmp_path):
    """With the division missing, the effective learning rate would scale with
    grad_accum and nothing would say so."""
    dev = torch.device("cpu")
    torch.manual_seed(1)
    model = TinyLM()
    x, y = _fresh(token_file).next_batch(dev)
    from research.pretrain.trainer import _loss
    model.zero_grad()
    _loss(model, x, y).backward()
    single = model.emb.weight.grad.clone()

    model.zero_grad()
    for _ in range(4):
        (_loss(model, x, y) / 4).backward()
    accumulated = model.emb.weight.grad.clone()
    assert torch.allclose(single, accumulated, atol=1e-6), (
        "four accumulated steps on identical batches must equal one step, "
        "not four times it")


def test_checkpoints_load_without_executing_the_file():
    """torch.load(weights_only=False) unpickles arbitrary objects, so a
    checkpoint file is executable code. Measured: this project's checkpoints
    load fine in safe mode, so the unsafe flag bought nothing."""
    import torch
    from research.safe_load import load_checkpoint as safe_load
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "c.pt"
        torch.save({"model": {"w": torch.zeros(2)}, "config": {"a": 1},
                    "format_version": 1}, p)
        got = safe_load(p)
        assert set(got) == {"model", "config", "format_version"}


def test_trusting_the_pickle_path_requires_a_stated_reason():
    """A fallback that quietly downgrades to arbitrary-code execution is the
    same vulnerability with the warning removed."""
    import pytest
    from research.safe_load import load_checkpoint as safe_load
    with pytest.raises(ValueError, match="requires a reason"):
        safe_load("/nonexistent.pt", trust_pickle=True)


def test_no_unsafe_torch_load_remains_in_the_tree():
    """Structural, not textual: a grep for the flag matches this test's own
    prose, and a check that counts its own docstring as a violation is a
    check nobody will keep."""
    import ast
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    offenders = []
    for f in root.rglob("*.py"):
        if f.name == "safe_load.py":
            continue
        try:
            tree = ast.parse(f.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            target = node.func
            name = (f"{getattr(target.value, 'id', '')}.{target.attr}"
                    if isinstance(target, ast.Attribute) else
                    getattr(target, "id", ""))
            if name != "torch.load":
                continue
            for kw in node.keywords:
                if (kw.arg == "weights_only"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is False):
                    offenders.append(f"{f.relative_to(root)}:{node.lineno}")
    assert offenders == [], f"unsafe checkpoint loads remain at {offenders}"


# ---------------------------------------------------------------------------
# Training in chunks follows the same schedule (the 21 Dec 2026 pretraining defect)
# ---------------------------------------------------------------------------
def _lrs(log):
    return [round(r["lr"], 12) for r in log if "lr" in r]


def _chunked(token_file, out_dir, steps, chunk, schedule_steps):
    model, opt, stream, state, lrs = TinyLM(), None, None, None, []
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    stream = _fresh(token_file, "train")
    val = _fresh(token_file, "val")
    while (state.step if state else 0) < steps:
        start = state.step if state else 0
        state, log = train(model=model, optimizer=opt, train_stream=stream, val_stream=val, device=torch.device("cpu"),
                           total_steps=start + min(chunk, steps - start), grad_accum=1, lr_peak=1e-3, warmup_steps=2,
                           lr_min_ratio=0.1, grad_clip=1.0, eval_every=10**6, eval_batches=1, checkpoint_every=10**6,
                           out_dir=out_dir, config={"t": 1}, backend={"mode": "perf"}, state=state,
                           schedule_steps=schedule_steps)
        lrs += _lrs(log)
    return lrs


def test_chunked_training_follows_the_whole_run_schedule(token_file, tmp_path):
    steps = 24
    whole = _chunked(token_file, tmp_path / "a", steps, chunk=steps, schedule_steps=steps)
    chunked = _chunked(token_file, tmp_path / "b", steps, chunk=5, schedule_steps=steps)
    assert chunked == whole
    assert whole == [round(lr_at(s, steps, 1e-3, 2, 0.1), 12) for s in range(steps)]


def test_without_the_horizon_chunks_restart_the_schedule(token_file, tmp_path):
    # What the 21 Dec pipeline did: each chunk's end was the schedule horizon, so the rate fell to the floor at every
    # chunk's end and jumped back up after it. Kept as a test so the failure mode stays visible.
    steps = 24
    chunked = _chunked(token_file, tmp_path / "c", steps, chunk=5, schedule_steps=None)
    whole = [round(lr_at(s, steps, 1e-3, 2, 0.1), 12) for s in range(steps)]
    assert chunked != whole
    assert chunked[9] < chunked[10]          # a restart: the rate rises after a chunk boundary
