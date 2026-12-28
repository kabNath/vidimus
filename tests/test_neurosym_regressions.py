"""Regression tests for defects found while extending the B6 tests.

Each test pins one defect, names how it was found, and states the expected
behaviour from the semantics the module documents, not from a run of the
code. The neurosymbolic layer is symbolic only: nothing here involves a
language model.
"""

from __future__ import annotations

from vidimus.neurosym.core import (
    Clause,
    Literal,
    Modality,
    Spec,
    Verdict,
    brute_force,
    evaluate,
    extract,
    solve,
)


def test_solve_branches_on_symbols_missing_from_the_symbol_list() -> None:
    """Found by reading `solve` while writing the truth-table comparison.

    `a ∨ b` is satisfiable. Before the fix, `solve` branched only on the
    symbols it was given, so with an empty list it ran out of choices while
    the clause was still open and answered UNSAT.
    """
    a, b = Literal("a"), Literal("b")
    formula = [Clause((a, b))]
    sat, model = solve(formula, [])
    assert sat is True
    assert model.get("a") is True or model.get("b") is True
    # A partial symbol list is just as bad as an empty one.
    sat, model = solve([Clause((a,)), Clause((-a, b))], ["a"])
    assert sat is True and model == {"a": True, "b": True}
    # And the reference agrees once given every symbol.
    assert brute_force(formula, ["a", "b"]) is True


def test_a_shall_not_exceed_bound_is_enforced_not_advisory() -> None:
    """Found by reading `extract` next to `evaluate`.

    "Latency shall not exceed 50 ms" is a mandatory bound. `extract` gives it
    modality PROHIBITED (the sentence contains "shall not") and folds the
    negation into the operator (`<=`). `evaluate` enforced only MANDATORY
    numeric constraints, so this bound was reported as advisory: a measured
    91 ms came back CONFORMANT -- the false conformant the module exists to
    prevent -- and a missing measurement was not reported at all.
    """
    spec, unparsed = extract("Latency shall not exceed 50 ms.")
    assert not unparsed and spec.numeric[0].modality is Modality.PROHIBITED

    over = Spec(numeric=spec.numeric, measurements={"latency": 91.0})
    r = evaluate(over)
    assert r.verdict is Verdict.NON_CONFORMANT
    assert any("latency" in v for v in r.violated)

    within = Spec(numeric=spec.numeric, measurements={"latency": 20.0})
    assert evaluate(within).verdict is Verdict.CONFORMANT

    unmeasured = evaluate(Spec(numeric=spec.numeric))
    assert unmeasured.verdict is Verdict.INDETERMINATE
    assert any("latency" in m for m in unmeasured.missing)

    # A SHOULD NOT bound stays advisory: violating it is reported, not enforced.
    soft, _ = extract("Latency should not exceed 50 ms.")
    r = evaluate(Spec(numeric=soft.numeric, measurements={"latency": 91.0}))
    assert r.verdict is Verdict.CONFORMANT and r.advisory


def test_a_prohibited_bound_takes_part_in_contradiction_detection() -> None:
    """Same defect, second symptom: SHALL NOT bounds were left out of the
    empty-interval check, so "shall not exceed 10" with "shall be at least
    50" was not seen as a contradiction."""
    spec, _ = extract("Latency shall not exceed 10 ms. Latency shall be at least 50 ms.")
    spec.measurements = {"latency": 30.0}
    r = evaluate(spec)
    assert r.verdict is Verdict.INDETERMINATE
    assert r.contradictions
