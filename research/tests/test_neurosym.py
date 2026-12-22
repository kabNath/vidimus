"""B6 tests. The solver is checked against brute force, not against itself.

A hand-written SAT solver that is only tested on cases its author thought of
is no more trustworthy than the model it is meant to check. So the core test
enumerates every formula up to a size where exhaustive enumeration is
feasible and compares DPLL's answer with brute force on all of them. If they
ever disagree, the solver is wrong and every verdict built on it is suspect.
"""

from __future__ import annotations

import itertools
import random

import pytest

from research.neurosym.benchmark import (HybridReasoner, StubReasoner,
                                         SymbolicReasoner, build_benchmark,
                                         run_comparison, score)
from research.neurosym.core import (Clause, Literal, Modality,
                                    NumericConstraint, Rule, Spec, Verdict,
                                    brute_force, evaluate, extract, solve)


def L(n, neg=False):
    return Literal(n, neg)


# ---------------------------------------------------------------------------
# The solver, against brute force
# ---------------------------------------------------------------------------
def _all_clauses(symbols, max_len):
    lits = [Literal(s, n) for s in symbols for n in (False, True)]
    for k in range(1, max_len + 1):
        for combo in itertools.combinations(lits, k):
            names = [l.name for l in combo]
            if len(set(names)) == len(names):      # no x ∨ ¬x
                yield Clause(combo)


@pytest.mark.parametrize("n_symbols", [2, 3])
def test_dpll_matches_brute_force_exhaustively(n_symbols):
    """Every formula of up to 3 clauses over 2-3 symbols, both ways."""
    symbols = [chr(ord("a") + i) for i in range(n_symbols)]
    pool = list(_all_clauses(symbols, max_len=2))
    checked = 0
    for size in (1, 2, 3):
        for formula in itertools.combinations(pool, size):
            f = list(formula)
            got, model = solve(f, symbols)
            want = brute_force(f, symbols)
            assert got == want, f"disagreement on {[str(c) for c in f]}"
            if got:
                # A claimed model must actually satisfy the formula.
                assert all(any(model.get(l.name, False) != l.negated
                               for l in c.literals) for c in f), \
                    f"claimed model does not satisfy {[str(c) for c in f]}"
            checked += 1
    # Every combination of up to 3 clauses from the pool was tried; the
    # expected count is a property of the enumeration, not a magic number.
    expected = sum(len(list(itertools.combinations(pool, k))) for k in (1, 2, 3))
    assert checked == expected, f"checked {checked}, expected {expected}"
    assert checked >= 90


def test_dpll_matches_brute_force_on_random_larger_formulas():
    rng = random.Random(0)
    symbols = [chr(ord("a") + i) for i in range(6)]
    for _ in range(400):
        f = []
        for _ in range(rng.randint(1, 10)):
            k = rng.randint(1, 3)
            names = rng.sample(symbols, k)
            f.append(Clause(tuple(Literal(n, rng.random() < 0.5)
                                  for n in names)))
        assert solve(f, symbols)[0] == brute_force(f, symbols)


def test_empty_formula_is_satisfiable_and_empty_clause_is_not():
    assert solve([], ["a"])[0] is True
    assert solve([Clause(())], ["a"])[0] is False


# ---------------------------------------------------------------------------
# Modality semantics
# ---------------------------------------------------------------------------
def test_should_violation_is_not_non_conformance():
    """The most common source of false NON_CONFORMANT verdicts."""
    spec = Spec(rules=[Rule("R1", (), L("logging"), Modality.RECOMMENDED)],
                facts={"logging": False})
    r = evaluate(spec)
    assert r.verdict is Verdict.CONFORMANT
    assert any("R1" in a for a in r.advisory), "the SHOULD must still be reported"


def test_shall_violation_is_non_conformance():
    spec = Spec(rules=[Rule("R1", (), L("encryption"))],
                facts={"encryption": False})
    assert evaluate(spec).verdict is Verdict.NON_CONFORMANT


def test_prohibited_condition_holding_is_non_conformance():
    spec = Spec(rules=[Rule("R1", (), L("legacy"), Modality.PROHIBITED)],
                facts={"legacy": True})
    assert evaluate(spec).verdict is Verdict.NON_CONFORMANT


def test_vacuous_rule_is_conformant():
    spec = Spec(rules=[Rule("R1", (L("active"),), L("auth"))],
                facts={"active": False, "auth": False})
    assert evaluate(spec).verdict is Verdict.CONFORMANT


# ---------------------------------------------------------------------------
# Missing premises produce a justified refusal, not a guess
# ---------------------------------------------------------------------------
def test_absent_measurement_gives_indeterminate_with_the_name():
    spec = Spec(numeric=[NumericConstraint("N1", "latency", "<=", 50.0)])
    r = evaluate(spec)
    assert r.verdict is Verdict.INDETERMINATE
    assert any("latency" in m for m in r.missing)


def test_one_bound_satisfied_and_one_unmeasured_is_not_conformant():
    """The conjunction is undecided. Answering CONFORMANT here is the error
    the three-verdict scheme exists to prevent."""
    spec = Spec(numeric=[NumericConstraint("N1", "throughput", ">=", 100.0),
                         NumericConstraint("N2", "latency", "<=", 50.0)],
                measurements={"latency": 10.0})
    assert evaluate(spec).verdict is Verdict.INDETERMINATE


def test_undetermined_premise_is_reported():
    spec = Spec(rules=[Rule("R1", (L("link_active"),), L("authenticated"))])
    r = evaluate(spec)
    assert r.verdict is Verdict.INDETERMINATE
    assert r.missing


# ---------------------------------------------------------------------------
# Contradictions
# ---------------------------------------------------------------------------
def test_empty_numeric_interval_is_a_contradiction():
    spec = Spec(numeric=[NumericConstraint("N1", "latency", "<=", 10.0),
                         NumericConstraint("N2", "latency", ">=", 50.0)],
                measurements={"latency": 30.0})
    r = evaluate(spec)
    assert r.verdict is Verdict.INDETERMINATE
    assert r.contradictions


def test_boundary_strictness_matters():
    """<=50 admits 50; <50 does not. A tolerance would have to be stated."""
    eq = Spec(numeric=[NumericConstraint("N", "x", "<=", 50.0)],
              measurements={"x": 50.0})
    lt = Spec(numeric=[NumericConstraint("N", "x", "<", 50.0)],
              measurements={"x": 50.0})
    assert evaluate(eq).verdict is Verdict.CONFORMANT
    assert evaluate(lt).verdict is Verdict.NON_CONFORMANT


def test_self_contradictory_spec_is_indeterminate_not_non_conformant():
    """Nothing could comply, so no configuration is at fault."""
    spec = Spec(rules=[Rule("R1", (), L("x")),
                       Rule("R2", (), L("x"), Modality.PROHIBITED)],
                facts={"x": True})
    r = evaluate(spec)
    assert r.verdict is Verdict.INDETERMINATE
    assert r.contradictions


# ---------------------------------------------------------------------------
# Extraction is conservative
# ---------------------------------------------------------------------------
def test_extraction_parses_a_numeric_shall():
    spec, unparsed = extract("Latency shall not exceed 50 ms.")
    assert len(spec.numeric) == 1
    assert spec.numeric[0].op == "<=" and spec.numeric[0].value == 50.0


def test_unparsed_sentences_are_reported_not_dropped():
    """An extraction gap must surface as INDETERMINATE, never as a silently
    incomplete CONFORMANT."""
    spec, unparsed = extract("The system shall be elegant and maintainable.")
    assert unparsed, "an unparseable requirement must be reported"
    assert not spec.numeric


def test_should_extracts_as_advisory():
    spec, _ = extract("Latency should not exceed 50 ms.")
    assert spec.numeric and spec.numeric[0].modality is Modality.RECOMMENDED


# ---------------------------------------------------------------------------
# The benchmark and its metrics
# ---------------------------------------------------------------------------
def test_benchmark_covers_every_category():
    cases = build_benchmark()
    cats = {c.category for c in cases}
    assert cats == {"satisfiable", "unsatisfiable", "ambiguous",
                    "incomplete", "contradictory"}
    assert len(cases) >= 25
    assert len({c.case_id for c in cases}) == len(cases), "duplicate case id"
    for c in cases:
        assert c.why, f"{c.case_id} has no stated reason"


def test_symbolic_reasoner_makes_no_false_conformant_verdict():
    """The failure a conformance tool must not make."""
    res = score(SymbolicReasoner(), build_benchmark())
    assert res["false_conformant"] == 0, [
        r for r in res["rows"]
        if r["expected"] == "non_conformant" and r["got"] == "conformant"]


def test_stub_is_labelled_and_does_make_false_conformant_verdicts():
    """The stub must be visibly a stub, and must demonstrate the failure
    mode -- otherwise the comparison shows nothing."""
    res = score(StubReasoner(), build_benchmark())
    assert res["is_stub"] is True
    assert res["false_conformant"] > 0
    assert res["correct_refusal_rate"] == 0.0, (
        "the stub never refuses; if it did, it would not be modelling an "
        "over-confident reasoner")


def test_hybrid_with_perfect_extraction_matches_the_solver():
    a = score(HybridReasoner(None), build_benchmark())
    b = score(SymbolicReasoner(), build_benchmark())
    assert a["accuracy"] == b["accuracy"]


def test_comparison_declares_the_stub():
    out = run_comparison()
    assert "stub" in out["caveat"].lower()
    assert out["variants"]["llm_only_STUB"]["is_stub"] is True
    assert out["variants"]["symbolic_only"]["is_stub"] is False


# ---------------------------------------------------------------------------
# Regression locks, and the limitation they cannot remove
# ---------------------------------------------------------------------------
def test_symbolic_solves_every_benchmark_case():
    """Locks 30/30 against regression.

    IT DOES NOT SHOW THE SOLVER IS GENERALLY CORRECT. The benchmark and the
    solver have the same author, so a case shape neither of them considered
    is absent from both, and a shared blind spot scores 100%. What this test
    protects is the behaviour already established; generality would need
    cases written by someone else, or drawn from real specifications.
    """
    res = score(SymbolicReasoner(), build_benchmark())
    assert res["accuracy"] == 1.0, [r for r in res["rows"] if not r["correct"]]
    assert res["correct_refusal_rate"] == 1.0


def test_entailment_not_satisfiability():
    """The bug this module existed to avoid, and briefly had.

    A requirement nothing has established must not be reported CONFORMANT
    because a satisfying assignment exists. Measured before the fix: the
    ambiguous category scored 0/4, every failure a false conformant.
    """
    spec = Spec(rules=[Rule("R1", (), L("system_is_secure"))])
    r = evaluate(spec)
    assert r.verdict is Verdict.INDETERMINATE, (
        "an unestablished requirement was satisfied by inventing the fact")
    assert any("R1" in m for m in r.missing)


def test_a_rule_does_not_entail_itself():
    """The second form of the same error: with the rule under test left in
    the premises, every requirement entails its own consequent."""
    spec = Spec(rules=[Rule("R1", (), L("x")), Rule("R2", (), L("y"))],
                facts={"y": True})
    r = evaluate(spec)
    assert r.verdict is Verdict.INDETERMINATE
    assert any("R1" in m for m in r.missing)
    assert not any("R2" in m for m in r.missing), (
        "R2's consequent is a declared fact, so it is established")


def test_hybrid_never_scores_worse_than_the_stub_on_false_conformants():
    """The comparison's point: symbolic verification removes the error class
    that matters, which the stub makes on 62% of non-conformant cases."""
    cases = build_benchmark()
    hybrid = score(HybridReasoner(None), cases)
    stub = score(StubReasoner(), cases)
    assert hybrid["false_conformant"] < stub["false_conformant"]
    assert hybrid["false_conformant"] == 0
