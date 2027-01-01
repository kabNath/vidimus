"""The token stream's order depends on (seed, split, epoch) only, not on the process (str hashes are randomised per process)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from research.pretrain.trainer import TokenStream

ROOT = Path(__file__).resolve().parents[2]
SNIPPET = (
    "import sys, numpy as np; from research.pretrain.trainer import TokenStream; "
    "s = TokenStream(sys.argv[1], 8, 2, 1234, sys.argv[2]); print(','.join(map(str, s._order[:20])))"
)


def _tokens(tmp_path) -> Path:
    f = tmp_path / "tokens.bin"
    np.arange(8 * 200 + 1, dtype=np.uint16).tofile(f)
    return f


def _order_in_new_process(f: Path, split: str, hashseed: str) -> str:
    env = {**os.environ, "PYTHONHASHSEED": hashseed, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-c", SNIPPET, str(f), split], env=env, capture_output=True, text=True,
                          check=True).stdout.strip()


def test_same_order_in_two_processes_with_different_hash_seeds(tmp_path):
    f = _tokens(tmp_path)
    assert _order_in_new_process(f, "val", "1") == _order_in_new_process(f, "val", "2")


def test_train_and_val_orders_differ(tmp_path):
    f = _tokens(tmp_path)
    assert _order_in_new_process(f, "val", "1") != _order_in_new_process(f, "train", "1")


def test_resume_restores_the_same_order(tmp_path):
    f = _tokens(tmp_path)
    a = TokenStream(f, 8, 2, 1234, "train")
    for _ in range(7):
        a.next_batch(__import__("torch").device("cpu"))
    st = a.state_dict()
    b = TokenStream(f, 8, 2, 1234, "train")
    b.load_state_dict(st)
    x1, _ = a.next_batch(__import__("torch").device("cpu"))
    x2, _ = b.next_batch(__import__("torch").device("cpu"))
    assert (x1 == x2).all()
