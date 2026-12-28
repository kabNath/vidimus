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
    NumericConstraint,
    Rule,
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


def test_a_requirement_stated_twice_does_not_establish_itself() -> None:
    """Found while writing the extended hand-written cases.

    Nothing is declared about `x`, so whether the configuration provides it
    is unknown and the verdict must be INDETERMINATE. Before the fix each
    copy of the requirement was entailed by the other copy and the verdict
    was CONFORMANT: a false conformant produced by repetition, which real
    specifications do (the same SHALL restated in two clauses).
    """
    L = Literal
    twice = Spec(rules=[Rule("R1", (), L("x")), Rule("R2", (), L("x"))])
    r = evaluate(twice)
    assert r.verdict is Verdict.INDETERMINATE
    assert any("R1" in m for m in r.missing) and any("R2" in m for m in r.missing)

    # The same, with a SHALL and an equivalent SHALL NOT.
    mixed = Spec(
        rules=[Rule("R1", (), L("x")), Rule("R2", (), L("x", True), Modality.PROHIBITED)]
    )
    assert evaluate(mixed).verdict is Verdict.INDETERMINATE

    # The same requirement under two different conditions that both hold.
    conditions = Spec(
        rules=[Rule("R1", (L("a"),), L("c")), Rule("R2", (L("b"),), L("c"))],
        facts={"a": True, "b": True},
    )
    assert evaluate(conditions).verdict is Verdict.INDETERMINATE

    # Declaring the fact settles it, and refuting it is a violation.
    assert evaluate(Spec(rules=twice.rules, facts={"x": True})).verdict is Verdict.CONFORMANT
    assert evaluate(Spec(rules=twice.rules, facts={"x": False})).verdict is (
        Verdict.NON_CONFORMANT
    )


def test_opposing_heads_under_different_premises_that_both_hold() -> None:
    """Found while writing the extended hand-written cases.

    "If p, x is required. If q, x is prohibited. p and q hold." No
    configuration with p and q can comply, which is the situation of the
    benchmark's con-04 (same antecedent, opposing consequents) and gets the
    same verdict: INDETERMINATE, with the contradiction named. Before the fix
    only identical antecedent sets were compared, and this shape came back
    NON_CONFORMANT, blaming the configuration for a defect of the text.
    """
    L = Literal
    rules = [Rule("R1", (L("p"),), L("x")), Rule("R2", (L("q"),), L("x"), Modality.PROHIBITED)]
    r = evaluate(Spec(rules=rules, facts={"p": True, "q": True, "x": True}))
    assert r.verdict is Verdict.INDETERMINATE
    assert r.contradictions and "R1" in r.contradictions[0] and "R2" in r.contradictions[0]

    # Only one premise holds: no conflict, and the applicable rule decides.
    only_p = evaluate(Spec(rules=rules, facts={"p": True, "q": False, "x": True}))
    assert only_p.verdict is Verdict.CONFORMANT
    only_q = evaluate(Spec(rules=rules, facts={"p": False, "q": True, "x": True}))
    assert only_q.verdict is Verdict.NON_CONFORMANT


def test_equal_to_and_not_equal_to_the_same_value_is_a_contradiction() -> None:
    """Found while writing the extended hand-written cases.

    "x shall be exactly 5" and "x shall not be 5" admit no value at all, like
    the benchmark's con-03 (exactly 100 and at least 200), and get the same
    verdict: INDETERMINATE with the contradiction named. Before the fix `!=`
    was treated as the whole real line, the contradiction went unseen, and
    whichever value was measured was reported NON_CONFORMANT.
    """
    bounds = [NumericConstraint("N1", "x", "==", 5.0), NumericConstraint("N2", "x", "!=", 5.0)]
    for measured in (5.0, 6.0):
        r = evaluate(Spec(numeric=bounds, measurements={"x": measured}))
        assert r.verdict is Verdict.INDETERMINATE, measured
        assert r.contradictions

    # `!=` alongside a range that is not a single point is satisfiable.
    ok = [NumericConstraint("N1", "x", "<=", 5.0), NumericConstraint("N2", "x", "!=", 5.0)]
    assert evaluate(Spec(numeric=ok, measurements={"x": 4.0})).verdict is Verdict.CONFORMANT
    assert evaluate(Spec(numeric=ok, measurements={"x": 5.0})).verdict is Verdict.NON_CONFORMANT
    # A point interval reached by <= and >= is fine without a matching !=.
    point = [NumericConstraint("N1", "x", "<=", 5.0), NumericConstraint("N2", "x", ">=", 5.0)]
    assert evaluate(Spec(numeric=point, measurements={"x": 5.0})).verdict is Verdict.CONFORMANT


def test_a_rule_already_discharged_by_the_facts_is_not_undecided() -> None:
    """Found while writing the extended hand-written cases.

    Each rule below holds in every configuration consistent with the declared
    facts, so it cannot make the verdict anything but CONFORMANT. Before the
    fix any undeclared premise made the rule "undetermined" and the verdict
    INDETERMINATE: an over-refusal, the opposite of the false conformant but
    still a wrong answer the module claims not to give.
    """
    cases = {
        # One conjunct is false: A ∧ B is false whatever B is.
        "false conjunct": Spec(
            rules=[Rule("R1", (Literal("A"), Literal("B")), Literal("C"))], facts={"A": False}
        ),
        # The consequent is declared: A → X holds whatever A is.
        "consequent declared": Spec(
            rules=[Rule("R1", (Literal("A"),), Literal("X"))], facts={"X": True}
        ),
        # A prohibition respected: nothing is sent, roaming or not.
        "prohibition respected": Spec(
            rules=[Rule("R1", (Literal("roaming"),), Literal("sent"), Modality.PROHIBITED)],
            facts={"sent": False},
        ),
        # A ∧ ¬A never holds.
        "impossible condition": Spec(
            rules=[Rule("R1", (Literal("A"), Literal("A", True)), Literal("X"))],
            facts={"X": False},
        ),
        # X → X is a tautology.
        "self-implying": Spec(rules=[Rule("R1", (Literal("X"),), Literal("X"))]),
    }
    for name, spec in cases.items():
        r = evaluate(spec)
        assert r.verdict is Verdict.CONFORMANT, (name, r.missing)

    # Not discharged: the premise is unknown and the consequent is false, so
    # the answer depends on the premise.
    open_case = Spec(rules=[Rule("R1", (Literal("A"),), Literal("X"))], facts={"X": False})
    assert evaluate(open_case).verdict is Verdict.INDETERMINATE
