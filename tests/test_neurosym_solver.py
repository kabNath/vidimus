"""The B6 DPLL solver, checked against an independent truth-table reference.

`vidimus.neurosym.core` ships its own `brute_force`, and the research suite
compares the solver with it. A reference that lives next to the code it
checks can share its mistakes, so the reference here is written separately:
clauses become pairs of bit masks and every assignment of up to 12 variables
is enumerated as an integer. It shares no code with the solver.

Three kinds of evidence:

* EXHAUSTIVE: every formula in two finite families, enumerated completely.
  The counts are computed from the enumeration and also stated, so a change
  in coverage is visible rather than silent.
* RANDOM: seeded random CNF up to 12 variables, around the 3-SAT phase
  transition (clause/variable ratio about 4.26, where instances are hardest
  and the SAT/UNSAT split is near even) and at the easy and over-constrained
  extremes.
* EDGE CASES: unit propagation, pure literals, assumptions, empty clauses,
  duplicate literals and tautologies.

For every formula the SAT/UNSAT answer must agree with the reference, and
every model the solver returns must actually satisfy the formula and respect
the assumptions. The solver is symbolic only; nothing here involves a model.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Iterable, Sequence

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vidimus.neurosym.core import Clause, Literal, solve

Formula = list[Clause]


# ---------------------------------------------------------------------------
# The independent reference
# ---------------------------------------------------------------------------
def _masks(formula: Sequence[Clause], names: Sequence[str]) -> list[tuple[int, int]]:
    index = {n: i for i, n in enumerate(names)}
    out = []
    for clause in formula:
        pos = neg = 0
        for lit in clause.literals:
            bit = 1 << index[lit.name]
            if lit.negated:
                neg |= bit
            else:
                pos |= bit
        out.append((pos, neg))
    return out


def reference_sat(
    formula: Sequence[Clause], names: Sequence[str], assume: dict[str, bool] | None = None
) -> bool:
    """Truth table: is some assignment consistent with `assume` a model?"""
    names = list(names)
    masks = _masks(formula, names)
    full = (1 << len(names)) - 1
    fixed_mask = fixed_val = 0
    for name, value in (assume or {}).items():
        if name in names:
            bit = 1 << names.index(name)
            fixed_mask |= bit
            fixed_val |= bit if value else 0
    for a in range(1 << len(names)):
        if a & fixed_mask != fixed_val:
            continue
        na = full & ~a
        if all((a & pos) or (na & neg) for pos, neg in masks):
            return True
    return False


def is_model(model: dict[str, bool], formula: Iterable[Clause]) -> bool:
    """Every clause has a literal that the model makes true.

    Strict about partial models: a variable the model leaves out makes no
    literal true, so a clause can only be satisfied by an assigned variable.
    """
    return all(
        any(lit.name in model and model[lit.name] != lit.negated for lit in c.literals)
        for c in formula
    )


def check(formula: Formula, names: Sequence[str], assume: dict[str, bool] | None = None) -> bool:
    """Solve, compare with the reference, verify the model. Returns the answer."""
    got, model = solve(formula, names, assume=assume)
    want = reference_sat(formula, names, assume)
    rendered = [str(c) for c in formula]
    assert got is want, f"solver says {got}, reference says {want}: {rendered} assume={assume}"
    if got:
        assert is_model(model, formula), f"returned {model} does not satisfy {rendered}"
        for name, value in (assume or {}).items():
            assert model.get(name) is value, f"model {model} overrides assumption {name}={value}"
    return got


def _names(n: int) -> list[str]:
    return [f"v{i}" for i in range(n)]


# ---------------------------------------------------------------------------
# Exhaustive families
# ---------------------------------------------------------------------------
def _proper_clauses(names: Sequence[str], max_width: int) -> list[Clause]:
    """Clauses over distinct variables (no x ∨ ¬x, no repeated literal)."""
    out = []
    for width in range(1, max_width + 1):
        for vars_ in itertools.combinations(names, width):
            for signs in itertools.product((False, True), repeat=width):
                out.append(Clause(tuple(Literal(v, s) for v, s in zip(vars_, signs, strict=True))))
    return out


def test_exhaustive_three_variables_up_to_four_clauses() -> None:
    """Every set of 0-4 distinct proper clauses of width 1-3 over 3 variables.

    Pool: 6 unit + 12 binary + 8 ternary clauses = 26. Formulas:
    C(26,0)+C(26,1)+C(26,2)+C(26,3)+C(26,4) = 1+26+325+2600+14950 = 17,902.
    """
    names = _names(3)
    pool = _proper_clauses(names, 3)
    assert len(pool) == 26
    checked = sat = 0
    for size in range(0, 5):
        for formula in itertools.combinations(pool, size):
            sat += check(list(formula), names)
            checked += 1
    assert checked == sum(math.comb(26, k) for k in range(5)) == 17_902
    # Both answers occur in quantity; a family that was all SAT would prove little.
    assert 0 < sat < checked
    assert checked - sat > 1_000


def test_exhaustive_degenerate_clauses() -> None:
    """Degenerate shapes the proper family excludes, enumerated completely.

    Pool over 2 variables: the empty clause, plus every multiset of 1-3
    literals from {a, ¬a, b, ¬b} -- so duplicate literals (a ∨ a) and
    tautologies (a ∨ ¬a) included: 1 + 4 + 10 + 20 = 35 clauses. Formulas:
    every set of 0-3 of them, 1+35+595+6545 = 7,176. Each is solved three
    ways: with the symbol list, with an empty list (the solver must find the
    symbols itself) and with an extra symbol that occurs nowhere.
    """
    names = _names(2)
    lits = [Literal(n, s) for n in names for s in (False, True)]
    pool = [Clause(())] + [
        Clause(combo)
        for width in (1, 2, 3)
        for combo in itertools.combinations_with_replacement(lits, width)
    ]
    assert len(pool) == 35
    checked = 0
    for size in range(0, 4):
        for formula in itertools.combinations(pool, size):
            f = list(formula)
            answer = check(f, names)
            got, model = solve(f, [])
            assert got is answer and (not got or is_model(model, f))
            got, model = solve(f, [*names, "unused"])
            assert got is answer and (not got or is_model(model, f))
            checked += 1
    assert checked == sum(math.comb(35, k) for k in range(4)) == 7_176


def test_exhaustive_with_every_assumption() -> None:
    """Every formula of 1-3 proper clauses over 3 variables (2,951 formulas),
    under every partial assumption over those variables (27 each: every
    variable true, false or free) -- 79,677 solver calls."""
    names = _names(3)
    pool = _proper_clauses(names, 3)
    assumptions = []
    for values in itertools.product((None, False, True), repeat=3):
        assumptions.append({n: v for n, v in zip(names, values, strict=True) if v is not None})
    assert len(assumptions) == 27
    formulas = [list(f) for size in (1, 2, 3) for f in itertools.combinations(pool, size)]
    assert len(formulas) == 26 + 325 + 2600 == 2_951
    for f in formulas:
        for assume in assumptions:
            check(f, names, assume)


# ---------------------------------------------------------------------------
# Random formulas up to 12 variables
# ---------------------------------------------------------------------------
def _random_ksat(rng: random.Random, n: int, m: int, k: int) -> Formula:
    names = _names(n)
    return [
        Clause(tuple(Literal(v, rng.random() < 0.5) for v in rng.sample(names, k)))
        for _ in range(m)
    ]


@pytest.mark.parametrize("n", [8, 10, 12])
def test_random_3sat_around_the_phase_transition(n: int) -> None:
    """3-SAT at clause/variable ratios 3.5, 4.0, 4.26, 4.5 and 5.0, 20
    formulas per ratio and seed 20261228 + n, so 100 formulas per size."""
    rng = random.Random(20261228 + n)
    sat = total = 0
    for ratio in (3.5, 4.0, 4.26, 4.5, 5.0):
        m = round(ratio * n)
        for _ in range(20):
            sat += check(_random_ksat(rng, n, m, 3), _names(n))
            total += 1
    assert total == 100
    # Around the transition both answers must be well represented, or the
    # sample is not exercising the hard region.
    assert 15 <= sat <= 85, f"{sat}/100 satisfiable at n={n}"


def test_random_easy_and_over_constrained_extremes() -> None:
    """Under-constrained (ratio 1-2, almost always SAT) and over-constrained
    (ratio 8-10, almost always UNSAT) 3-SAT, plus mixed clause widths 1-4,
    for 3 to 12 variables. 340 formulas, seed 7."""
    rng = random.Random(7)
    count = 0
    for n in range(3, 13):
        for ratio in (1.0, 2.0, 8.0, 10.0):
            for _ in range(5):
                check(_random_ksat(rng, n, max(1, round(ratio * n)), 3), _names(n))
                count += 1
        for _ in range(14):
            names = _names(n)
            f = [
                Clause(
                    tuple(
                        Literal(v, rng.random() < 0.5)
                        for v in rng.sample(names, rng.randint(1, min(4, n)))
                    )
                )
                for _ in range(rng.randint(1, 4 * n))
            ]
            check(f, names)
            count += 1
    assert count == 340


def test_random_with_assumptions() -> None:
    """3-SAT near the transition, 6-10 variables, under random partial
    assumptions. 200 formulas, seed 11."""
    rng = random.Random(11)
    for _ in range(200):
        n = rng.randint(6, 10)
        names = _names(n)
        f = _random_ksat(rng, n, round(4.26 * n), 3)
        assume = {v: rng.random() < 0.5 for v in rng.sample(names, rng.randint(0, n // 2))}
        check(f, names, assume)


_literal = st.builds(Literal, st.sampled_from(_names(5)), st.booleans())
_clause = st.builds(lambda ls: Clause(tuple(ls)), st.lists(_literal, min_size=0, max_size=4))


@settings(max_examples=400, derandomize=True, deadline=None)
@given(
    formula=st.lists(_clause, max_size=12),
    assumed=st.dictionaries(st.sampled_from(_names(5)), st.booleans(), max_size=3),
)
def test_property_agrees_with_the_reference(formula: Formula, assumed: dict[str, bool]) -> None:
    """Arbitrary clause lists over 5 variables, empty and duplicated clauses
    and literals allowed, under arbitrary assumptions. Derandomized, so the
    examples are the same on every run and in CI."""
    check(formula, _names(5), assumed)


# ---------------------------------------------------------------------------
# Edge cases, each with the answer worked out by hand
# ---------------------------------------------------------------------------
a, b, c, d = (Literal(x) for x in "abcd")


def test_empty_formula_and_empty_symbol_list() -> None:
    # No clause to falsify: satisfiable, and nothing needs assigning.
    assert solve([], []) == (True, {})


def test_empty_clause_is_unsatisfiable_wherever_it_appears() -> None:
    # An empty disjunction is false under every assignment.
    assert solve([Clause(())], ["a"])[0] is False
    assert solve([Clause((a,)), Clause(()), Clause((b,))], ["a", "b"])[0] is False


def test_unit_chain_is_propagated_to_a_forced_model() -> None:
    # a; a -> b; b -> c; c -> d. Every variable is forced true.
    f = [Clause((a,)), Clause((-a, b)), Clause((-b, c)), Clause((-c, d))]
    assert solve(f, "abcd") == (True, {"a": True, "b": True, "c": True, "d": True})


def test_unit_chain_ending_in_conflict() -> None:
    # a; a -> b; b -> c; ¬c. Propagation reaches c and ¬c: unsatisfiable.
    f = [Clause((a,)), Clause((-a, b)), Clause((-b, c)), Clause((-c,))]
    assert solve(f, "abc")[0] is False


def test_complementary_units() -> None:
    assert solve([Clause((a,)), Clause((-a,))], ["a"])[0] is False


def test_unit_against_an_assumption() -> None:
    # The clause forces a, the assumption says ¬a.
    assert solve([Clause((a,))], ["a"], assume={"a": False})[0] is False
    # And an assumption that agrees is kept.
    assert solve([Clause((a,))], ["a"], assume={"a": True}) == (True, {"a": True})


def test_assumption_on_a_symbol_absent_from_the_clauses_is_kept() -> None:
    sat, model = solve([Clause((a,))], ["a", "z"], assume={"z": False})
    assert sat is True and model["z"] is False and model["a"] is True


def test_pure_literal_formula() -> None:
    # In (¬a ∨ b), (¬a ∨ c), (b ∨ ¬c), a occurs only negatively and b only
    # positively, so a = false, b = true satisfies every clause whatever c is.
    # The solver has no pure-literal rule; it must still find a model.
    f = [Clause((-a, b)), Clause((-a, c)), Clause((b, -c))]
    sat, model = solve(f, "abc")
    assert sat is True and is_model(model, f)


def test_tautology_and_duplicate_literals_alone() -> None:
    # a ∨ ¬a holds under every assignment; a ∨ a is just a.
    assert solve([Clause((a, -a))], ["a"])[0] is True
    sat, model = solve([Clause((a, a))], ["a"])
    assert sat is True and model["a"] is True
    assert solve([Clause((a, a)), Clause((-a, -a))], ["a"])[0] is False


def test_all_sign_patterns_over_two_variables_is_unsatisfiable() -> None:
    # The four binary clauses over a, b rule out each of the four assignments.
    f = [Clause((a, b)), Clause((a, -b)), Clause((-a, b)), Clause((-a, -b))]
    assert solve(f, "ab")[0] is False
    # Dropping any one leaves exactly the assignment it excluded.
    for i in range(4):
        sat, model = solve(f[:i] + f[i + 1 :], "ab")
        assert sat is True and is_model(model, f[:i] + f[i + 1 :])


def test_pigeonhole_three_into_two_is_unsatisfiable() -> None:
    # Three pigeons, two holes: p_ij = pigeon i in hole j. Each pigeon in some
    # hole, no hole holding two pigeons. Unsatisfiable by counting, and a
    # classic hard case for resolution-based solvers.
    p = {(i, j): Literal(f"p{i}{j}") for i in range(3) for j in range(2)}
    f = [Clause((p[i, 0], p[i, 1])) for i in range(3)]
    f += [
        Clause((-p[i, j], -p[k, j]))
        for j in range(2)
        for i, k in itertools.combinations(range(3), 2)
    ]
    assert solve(f, [x.name for x in p.values()])[0] is False
    assert reference_sat(f, [x.name for x in p.values()]) is False
