"""The two comparison rules. No model is loaded and nothing is trained."""
import pytest

from research.adapt.replicate import compare


def score(a, b):
    return {"t1": {"n": 5, "correct": a}, "t2": {"n": 5, "correct": b}, "_overall": {"n": 10, "correct": a + b}}


def test_same_total_with_other_items_is_not_the_same_result():
    c = compare(score(2, 3), score(3, 2))
    assert c["same_total"] and not c["same_per_task"]


def test_a_difference_is_reported_and_another_sample_refused():
    assert compare(score(2, 3), score(2, 2))["difference"] == -1
    other = score(2, 3)
    other["_overall"]["n"] = 9
    with pytest.raises(ValueError, match="not comparable"):
        compare(score(2, 3), other)


def test_export_comparison_sees_one_changed_value():
    torch = pytest.importorskip("torch")
    from research.posttrain.check_export import compare_tensors
    a = {"w": torch.zeros(3), "lm_head.weight": torch.zeros(3)}
    assert compare_tensors(a, {"w": torch.zeros(3)})["identical"]
    assert compare_tensors(a, {"w": torch.tensor([0.0, 0.0, 1e-7])})["different"] == ["w"]
    assert not compare_tensors(a, {})["identical"]
