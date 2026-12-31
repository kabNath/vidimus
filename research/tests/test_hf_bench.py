"""Offline checks of the B8 v2 helpers."""

import numpy as np

from research.infer.hf_bench import kv_cache_bytes, paired_ci


def test_kv_cache_size_for_the_98m_geometry():
    # 12 layers, d_model 768, batch 1, 576 positions, 2 bytes: 2 * 12 * 576 * 768 * 2 = 21,233,664 bytes
    assert kv_cache_bytes(12, 768, 1, 576, 2) == 21_233_664
    assert kv_cache_bytes(12, 768, 8, 576, 2) == 8 * 21_233_664


def test_paired_interval_brackets_a_known_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(3, 0.3, 64)
    lo, hi = paired_ci(a, a + 0.01)
    assert abs(lo - 0.01) < 1e-9 and abs(hi - 0.01) < 1e-9  # a constant shift has a zero-width interval
    lo, hi = paired_ci(a, a + 0.01 + rng.normal(0, 0.05, 64))
    assert lo < 0.01 + 0.03 and hi > 0.01 - 0.03 and lo < hi
