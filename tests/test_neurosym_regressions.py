"""Regression tests for defects found while extending the B6 tests.

Each test pins one defect, names how it was found, and states the expected
behaviour from the semantics the module documents, not from a run of the
code. The neurosymbolic layer is symbolic only: nothing here involves a
language model.
"""

from __future__ import annotations

from vidimus.neurosym.core import Clause, Literal, brute_force, solve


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
