"""Extended hand-written B6 cases, and the benchmark harness itself.

`vidimus.neurosym.benchmark.build_benchmark` holds the original 30 cases and
is left unchanged, so the recorded B6 result (30/30, symbolic only) stays
comparable. The cases below are additional. They target requirement shapes
the 30 do not: chains, conjunctive and negated conditions, case splits,
conditional prohibitions, conflicts under different conditions, degenerate
rules (repeated atoms, contradictory or self-implying conditions), empty
specifications and more numeric boundaries.

HOW THE EXPECTED VERDICTS WERE SET. Each one was worked out by hand from the
semantics the module documents, before the case was run, and the reasoning
is written next to it:

* CONFORMANT: every mandatory (SHALL / SHALL NOT) requirement holds in EVERY
  configuration consistent with the declared facts and measurements.
* NON_CONFORMANT: some mandatory requirement fails in every such
  configuration.
* INDETERMINATE: the specification contradicts itself (no configuration
  could comply), or the declared facts leave a mandatory requirement
  undecided.
* SHOULD and MAY are reported, never enforced.

Writing these cases exposed defects in the code, never in the cases; each
was fixed in its own commit with a regression test in
`test_neurosym_regressions.py`. While drafting, probing the shapes against
the code showed: a requirement stated twice established itself (a false
CONFORMANT, x-edge-07); conflicting requirements under different conditions
were blamed on the configuration (x-conf-01); `== v` together with `!= v`
went unseen (x-conf-06). Reading `extract` next to `evaluate` showed that a
SHALL NOT numeric bound was treated as advisory (a false CONFORMANT,
x-num-02), and reading `solve` that it ignored symbols missing from its
argument. The first full run of the draft then disagreed on five cases
(x-cond-03, x-cond-07, x-mod-03, x-edge-05, x-edge-06): rules already
discharged by a declared fact were reported as undecided. No expectation
below was changed to match the code.

WHAT THIS DOES NOT SHOW. The cases and the solver fixes have the same author
(an AI assistant), so a blind spot shared by both is invisible here. These
are not an independent human review, and they are not real specification
text. The language-model arm of B6 is still a stub (`StubReasoner`); nothing
here measures a model.
"""

from __future__ import annotations

import json
from pathlib import Path

from vidimus.neurosym.benchmark import (
    Case,
    HybridReasoner,
    StubReasoner,
    SymbolicReasoner,
    build_benchmark,
    run_comparison,
    score,
)
from vidimus.neurosym.core import (
    Literal,
    Modality,
    NumericConstraint,
    Rule,
    Spec,
    Verdict,
    evaluate,
    extract,
)

M, P, R, OPT = Modality.MANDATORY, Modality.PROHIBITED, Modality.RECOMMENDED, Modality.OPTIONAL
C, N, IND = Verdict.CONFORMANT, Verdict.NON_CONFORMANT, Verdict.INDETERMINATE


def L(name: str, negated: bool = False) -> Literal:
    return Literal(name, negated)


def NC(cid: str, var: str, op: str, value: float, mod: Modality = M) -> NumericConstraint:
    return NumericConstraint(cid, var, op, value, mod)


def _extracted(text: str) -> list[NumericConstraint]:
    spec, unparsed = extract(text)
    assert not unparsed, unparsed
    return spec.numeric


def extended_cases() -> list[Case]:
    cases: list[Case] = []

    def add(cid: str, cat: str, prose: str, spec: Spec, expected: Verdict, why: str) -> None:
        cases.append(Case(cid, cat, prose, spec, expected, why))

    # --- chains of implications ------------------------------------------
    add(
        "x-chain-01",
        "satisfiable",
        "If A then B shall hold. If B then C shall hold. A, B and C hold.",
        Spec(
            rules=[Rule("R1", (L("A"),), L("B")), Rule("R2", (L("B"),), L("C"))],
            facts={"A": True, "B": True, "C": True},
        ),
        C,
        # Both rules apply (A, B true) and both consequents are declared true.
        "every applicable consequent is declared true",
    )
    add(
        "x-chain-02",
        "unsatisfiable",
        "If A then B shall hold. If B then C shall hold. A and B hold, C does not.",
        Spec(
            rules=[Rule("R1", (L("A"),), L("B")), Rule("R2", (L("B"),), L("C"))],
            facts={"A": True, "B": True, "C": False},
        ),
        N,
        # R2 applies (B true) and its consequent C is declared false.
        "the end of the chain is refuted",
    )
    add(
        "x-chain-03",
        "incomplete",
        "If A then B shall hold. If B then C shall hold. A and C hold.",
        Spec(
            rules=[Rule("R1", (L("A"),), L("B")), Rule("R2", (L("B"),), L("C"))],
            facts={"A": True, "C": True},
        ),
        IND,
        # R1 applies and demands B, which nobody declared; C being true says
        # nothing about B (affirming the consequent). With B false, R1 is
        # violated; with B true, everything holds. Undecided.
        "C holding does not establish B; concluding it would affirm the consequent",
    )
    add(
        "x-chain-04",
        "contradictory",
        "A shall hold. If A then B shall hold. B shall not hold.",
        Spec(
            rules=[Rule("R1", (), L("A")), Rule("R2", (L("A"),), L("B")), Rule("R3", (), L("B"), P)]
        ),
        IND,
        # R1 forces A, R2 then forces B, R3 forbids B: no assignment satisfies
        # the three mandatory rules together, whatever the facts.
        "a chain of mandatory rules forces what another forbids",
    )

    # --- conjunctive and negated conditions -------------------------------
    add(
        "x-cond-01",
        "satisfiable",
        "If A and B, then C shall hold. A holds, B does not, C does not.",
        Spec(
            rules=[Rule("R1", (L("A"), L("B")), L("C"))], facts={"A": True, "B": False, "C": False}
        ),
        C,
        # The condition A ∧ B is false because B is false: the rule does not apply.
        "a conjunctive condition with one false conjunct does not apply",
    )
    add(
        "x-cond-02",
        "incomplete",
        "If A and B, then C shall hold. A holds, C does not. B is not stated.",
        Spec(rules=[Rule("R1", (L("A"), L("B")), L("C"))], facts={"A": True, "C": False}),
        IND,
        # If B is true the rule applies and C false violates it; if B is
        # false the rule does not apply. The answer depends on B.
        "the verdict turns on the undeclared conjunct",
    )
    add(
        "x-cond-03",
        "satisfiable",
        "If A and B, then C shall hold. A does not hold. B and C are not stated.",
        Spec(rules=[Rule("R1", (L("A"), L("B")), L("C"))], facts={"A": False}),
        C,
        # A is false, so A ∧ B is false whatever B is: the rule never applies
        # to this configuration, and nothing else is required.
        "one false conjunct discharges the rule without the others",
    )
    add(
        "x-cond-04",
        "satisfiable",
        "Unless encrypted, the link shall be disabled. The link is not encrypted and is disabled.",
        Spec(
            rules=[Rule("R1", (L("encrypted", True),), L("link_disabled"))],
            facts={"encrypted": False, "link_disabled": True},
        ),
        C,
        # The negated condition ¬encrypted holds, and the consequent holds.
        "a negated condition that holds, with its consequent met",
    )
    add(
        "x-cond-05",
        "satisfiable",
        "Unless encrypted, the link shall be disabled. The link is encrypted and enabled.",
        Spec(
            rules=[Rule("R1", (L("encrypted", True),), L("link_disabled"))],
            facts={"encrypted": True, "link_disabled": False},
        ),
        C,
        # ¬encrypted is false: the rule does not apply, so the enabled link is allowed.
        "a negated condition that fails: the rule does not apply",
    )
    add(
        "x-cond-06",
        "unsatisfiable",
        "If A, X shall hold. If not A, X shall hold. X does not hold. A is not stated.",
        Spec(
            rules=[Rule("R1", (L("A"),), L("X")), Rule("R2", (L("A", True),), L("X"))],
            facts={"X": False},
        ),
        N,
        # Case split: A is true or false. If true, R1 applies and X false
        # violates it; if false, R2 applies and is violated. Every
        # configuration consistent with the facts violates a SHALL.
        "whichever value A takes, an applicable rule demands X, and X is false",
    )
    add(
        "x-cond-07",
        "satisfiable",
        "If the link is active the node shall authenticate. The node authenticates. "
        "Whether the link is active is not stated.",
        Spec(
            rules=[Rule("R1", (L("link_active"),), L("authenticated"))],
            facts={"authenticated": True},
        ),
        C,
        # Whether or not the rule applies, its consequent is declared true, so
        # it holds in every configuration consistent with the facts.
        "the consequent holds, so the unknown condition cannot matter",
    )

    # --- conditional modalities ------------------------------------------
    add(
        "x-mod-01",
        "satisfiable",
        "When roaming, user data shall not be sent. The device is not roaming and sends data.",
        Spec(
            rules=[Rule("R1", (L("roaming"),), L("data_sent"), P)],
            facts={"roaming": False, "data_sent": True},
        ),
        C,
        # The prohibition applies only when roaming, which is false.
        "a conditional prohibition whose condition is false",
    )
    add(
        "x-mod-02",
        "unsatisfiable",
        "When roaming, user data shall not be sent. The device is roaming and sends data.",
        Spec(
            rules=[Rule("R1", (L("roaming"),), L("data_sent"), P)],
            facts={"roaming": True, "data_sent": True},
        ),
        N,
        # The condition holds and the prohibited action is declared.
        "a conditional prohibition that applies and is breached",
    )
    add(
        "x-mod-03",
        "satisfiable",
        "When roaming, user data shall not be sent. No data is sent. Roaming is not stated.",
        Spec(rules=[Rule("R1", (L("roaming"),), L("data_sent"), P)], facts={"data_sent": False}),
        C,
        # Nothing is sent, so the prohibition is respected whether or not roaming.
        "a prohibition respected in every case needs no condition",
    )
    add(
        "x-mod-04",
        "satisfiable",
        "If A, X should hold. A holds, X does not.",
        Spec(rules=[Rule("R1", (L("A"),), L("X"), R)], facts={"A": True, "X": False}),
        C,
        # A conditional SHOULD is still a SHOULD: reported, not enforced.
        "a conditional recommendation is advisory",
    )
    add(
        "x-mod-05",
        "satisfiable",
        "If A, X may hold. A holds; X is not stated.",
        Spec(rules=[Rule("R1", (L("A"),), L("X"), OPT)], facts={"A": True}),
        C,
        # MAY grants a permission and imposes nothing; there is no mandatory
        # requirement left to decide.
        "a permission imposes no requirement",
    )
    add(
        "x-mod-06",
        "satisfiable",
        "X shall hold. X should not hold. X holds.",
        Spec(rules=[Rule("R1", (), L("X")), Rule("R2", (), L("X", True), R)], facts={"X": True}),
        C,
        # The SHALL is met. A SHOULD pointing the other way is advisory: it
        # cannot make the specification contradictory or the device
        # non-conformant.
        "an advisory rule against a mandatory one is not a contradiction",
    )
    add(
        "x-mod-07",
        "incomplete",
        "X shall hold. X should hold. X is not stated.",
        Spec(rules=[Rule("R1", (), L("X")), Rule("R2", (), L("X"), R)]),
        IND,
        # The recommendation does not establish X; the SHALL is undecided.
        "restating a SHALL as a SHOULD establishes nothing",
    )

    # --- conflicts -------------------------------------------------------
    add(
        "x-conf-01",
        "contradictory",
        "If P, X shall hold. If Q, X shall not hold. P and Q hold.",
        Spec(
            rules=[Rule("R1", (L("P"),), L("X")), Rule("R2", (L("Q"),), L("X"), P)],
            facts={"P": True, "Q": True, "X": True},
        ),
        IND,
        # Both conditions hold, so the text demands X and forbids it: no
        # configuration with P and Q can comply (the shape of con-04, with
        # different conditions).
        "requirements that conflict under the declared conditions",
    )
    add(
        "x-conf-02",
        "satisfiable",
        "If P, X shall hold. If Q, X shall not hold. P holds, Q does not, X holds.",
        Spec(
            rules=[Rule("R1", (L("P"),), L("X")), Rule("R2", (L("Q"),), L("X"), P)],
            facts={"P": True, "Q": False, "X": True},
        ),
        C,
        # Only R1 applies, and X holds.
        "potentially conflicting rules, only one of which applies",
    )
    add(
        "x-conf-03",
        "satisfiable",
        "If P, X shall hold. If not P, X shall not hold. P and X hold.",
        Spec(
            rules=[Rule("R1", (L("P"),), L("X")), Rule("R2", (L("P", True),), L("X"), P)],
            facts={"P": True, "X": True},
        ),
        C,
        # The two conditions are mutually exclusive, so the rules never
        # conflict; under P the required X holds.
        "opposing requirements under exclusive conditions are not a conflict",
    )
    add(
        "x-conf-04",
        "contradictory",
        "Latency shall be below 10 ms. Latency shall exceed 10 ms. Latency is 10 ms.",
        Spec(
            numeric=[NC("N1", "latency", "<", 10.0), NC("N2", "latency", ">", 10.0)],
            measurements={"latency": 10.0},
        ),
        IND,
        # x < 10 and x > 10 have an empty intersection.
        "two strict bounds meeting at one excluded point",
    )
    add(
        "x-conf-05",
        "contradictory",
        "Latency shall be below 10 ms. Latency shall be at least 10 ms. Latency is 9 ms.",
        Spec(
            numeric=[NC("N1", "latency", "<", 10.0), NC("N2", "latency", ">=", 10.0)],
            measurements={"latency": 9.0},
        ),
        IND,
        # [10, ∞) and (-∞, 10) are disjoint.
        "a strict and a non-strict bound that do not overlap",
    )
    add(
        "x-conf-06",
        "contradictory",
        "The mode shall be exactly 5. The mode shall not be 5. The mode is 5.",
        Spec(
            numeric=[NC("N1", "mode", "==", 5.0), NC("N2", "mode", "!=", 5.0)],
            measurements={"mode": 5.0},
        ),
        IND,
        # No value equals 5 and differs from 5.
        "equality and inequality on the same value",
    )
    add(
        "x-conf-07",
        "satisfiable",
        "Latency should not exceed 10 ms. Latency should be at least 50 ms. Latency is 30 ms.",
        Spec(
            numeric=[NC("N1", "latency", "<=", 10.0, R), NC("N2", "latency", ">=", 50.0, R)],
            measurements={"latency": 30.0},
        ),
        C,
        # Advisory bounds that cannot both hold make the advice inconsistent,
        # not the specification: no SHALL exists, so nothing is violated.
        "incompatible recommendations do not make a specification contradictory",
    )

    # --- numeric boundaries ------------------------------------------------
    add(
        "x-num-01",
        "satisfiable",
        "Latency shall not exceed 50 ms. Latency is 50 ms.",
        Spec(numeric=_extracted("Latency shall not exceed 50 ms."), measurements={"latency": 50.0}),
        C,
        # Extracted as <= 50 (SHALL NOT); 50 <= 50.
        "an extracted SHALL NOT bound met at its boundary",
    )
    add(
        "x-num-02",
        "unsatisfiable",
        "Latency shall not exceed 50 ms. Latency is 91 ms.",
        Spec(numeric=_extracted("Latency shall not exceed 50 ms."), measurements={"latency": 91.0}),
        N,
        # A SHALL NOT bound is mandatory; 91 > 50.
        "an extracted SHALL NOT bound that is exceeded",
    )
    add(
        "x-num-03",
        "unsatisfiable",
        "Latency shall not exceed 50 ms and shall not exceed 30 ms. Latency is 40 ms.",
        Spec(
            numeric=[NC("N1", "latency", "<=", 50.0), NC("N2", "latency", "<=", 30.0)],
            measurements={"latency": 40.0},
        ),
        N,
        # Meeting the looser bound does not excuse missing the tighter one.
        "two compatible upper bounds, the tighter one violated",
    )
    add(
        "x-num-04",
        "satisfiable",
        "The ratio shall be at most 5 and at least 5. The ratio is 5.",
        Spec(
            numeric=[NC("N1", "ratio", "<=", 5.0), NC("N2", "ratio", ">=", 5.0)],
            measurements={"ratio": 5.0},
        ),
        C,
        # The admissible set is the single point 5, and 5 was measured.
        "a single-point interval, met exactly",
    )
    add(
        "x-num-05",
        "unsatisfiable",
        "The offset shall be at least -10. The offset is -10.5.",
        Spec(numeric=[NC("N1", "offset", ">=", -10.0)], measurements={"offset": -10.5}),
        N,
        # -10.5 < -10.
        "a negative bound, missed",
    )
    add(
        "x-num-06",
        "satisfiable",
        "The channel shall not be 13. The channel is 11. Temperature is 70.",
        Spec(
            numeric=[NC("N1", "channel", "!=", 13.0)],
            measurements={"channel": 11.0, "temperature": 70.0},
        ),
        C,
        # 11 != 13; a measurement nothing constrains is irrelevant.
        "an inequality met, and an unconstrained measurement ignored",
    )
    add(
        "x-num-07",
        "unsatisfiable",
        "Power shall not exceed 20 dBm. The device shall authenticate. Power is 25 dBm; "
        "authentication is not stated.",
        Spec(
            rules=[Rule("R1", (), L("authenticated"))],
            numeric=[NC("N1", "power", "<=", 20.0)],
            measurements={"power": 25.0},
        ),
        N,
        # The power bound is violated in every configuration, so the device
        # cannot conform whatever the missing fact turns out to be.
        "a definite violation decides the verdict even with a premise missing",
    )
    add(
        "x-num-08",
        "satisfiable",
        "Jitter may be kept at or below 5 ms (a MAY-level bound). Jitter is 9 ms.",
        Spec(numeric=[NC("N1", "jitter", "<=", 5.0, OPT)], measurements={"jitter": 9.0}),
        C,
        # A MAY-level bound is not a requirement.
        "an optional bound is not enforced",
    )

    # --- degenerate rules and empty specifications ------------------------
    add(
        "x-edge-01",
        "satisfiable",
        "(An empty specification.)",
        Spec(),
        C,
        # Nothing is required, so nothing can be unmet. An extraction that
        # produced nothing is a separate failure, surfaced by extract()'s
        # `unparsed` list, not by the solver.
        "no requirement, so none is violated",
    )
    add(
        "x-edge-02",
        "satisfiable",
        "(Facts only.) Encryption is enabled.",
        Spec(facts={"encryption": True}),
        C,
        # Facts without requirements impose nothing.
        "declared facts with no requirement",
    )
    add(
        "x-edge-03",
        "satisfiable",
        "If A and A, then X shall hold. A and X hold.",
        Spec(rules=[Rule("R1", (L("A"), L("A")), L("X"))], facts={"A": True, "X": True}),
        C,
        # A ∧ A is A; the rule applies and X holds.
        "a repeated atom in the condition, rule met",
    )
    add(
        "x-edge-04",
        "unsatisfiable",
        "If A and A, then X shall hold. A holds, X does not.",
        Spec(rules=[Rule("R1", (L("A"), L("A")), L("X"))], facts={"A": True, "X": False}),
        N,
        # A ∧ A is A; the rule applies and X is false.
        "a repeated atom in the condition, rule violated",
    )
    add(
        "x-edge-05",
        "satisfiable",
        "If A and not A, then X shall hold. X does not hold. A is not stated.",
        Spec(rules=[Rule("R1", (L("A"), L("A", True)), L("X"))], facts={"X": False}),
        C,
        # A ∧ ¬A is false in every configuration: the rule can never apply.
        "a condition that can never hold makes the rule vacuous",
    )
    add(
        "x-edge-06",
        "satisfiable",
        "If X, then X shall hold. Nothing is stated.",
        Spec(rules=[Rule("R1", (L("X"),), L("X"))]),
        C,
        # X → X is a tautology; it holds in every configuration.
        "a self-implying rule requires nothing",
    )
    add(
        "x-edge-07",
        "incomplete",
        "X shall hold. (Stated again elsewhere:) X shall hold. X is not stated.",
        Spec(rules=[Rule("R1", (), L("X")), Rule("R2", (), L("X"))]),
        IND,
        # Repetition is not evidence: whether X holds is unknown.
        "a requirement stated twice is still undecided",
    )
    add(
        "x-edge-08",
        "satisfiable",
        "X should hold. Y may hold. Neither holds.",
        Spec(
            rules=[Rule("R1", (), L("X"), R), Rule("R2", (), L("Y"), OPT)],
            facts={"X": False, "Y": False},
        ),
        C,
        # Only advisory rules; none is enforced.
        "a specification of recommendations and permissions only",
    )

    # --- ambiguity ---------------------------------------------------------
    add(
        "x-amb-01",
        "ambiguous",
        "The device shall support the latest version. Version 3 is supported.",
        Spec(rules=[Rule("R1", (), L("supports_latest_version"))], facts={"supports_v3": True}),
        IND,
        # "Latest" is not fixed by the text; v3 support does not establish it.
        "a moving reference cannot be established by a fixed fact",
    )
    add(
        "x-amb-02",
        "ambiguous",
        "Throughput shall be adequate for typical use. Throughput is 150 Mbps.",
        Spec(rules=[Rule("R1", (), L("throughput_adequate"))], measurements={"throughput": 150.0}),
        IND,
        # No threshold defines "adequate"; a measurement cannot settle it.
        "a measurement against an undefined threshold",
    )
    return cases


# ---------------------------------------------------------------------------
def test_extended_cases_are_well_formed() -> None:
    cases = extended_cases()
    original = {c.case_id for c in build_benchmark()}
    assert len(cases) == 43
    assert len({c.case_id for c in cases}) == len(cases), "duplicate case id"
    assert not original & {c.case_id for c in cases}, "case id collides with the benchmark"
    assert {c.category for c in cases} == {
        "satisfiable",
        "unsatisfiable",
        "ambiguous",
        "incomplete",
        "contradictory",
    }
    for c in cases:
        assert c.why and c.prose, c.case_id
        assert c.to_dict()["expected"] == c.expected.value


def test_symbolic_reasoner_on_the_extended_cases() -> None:
    res = score(SymbolicReasoner(), extended_cases())
    wrong = [r for r in res["rows"] if not r["correct"]]
    assert not wrong, wrong
    assert res["false_conformant"] == 0
    assert res["correct_refusal_rate"] == 1.0
    assert res["over_refusal"] == 0


def test_every_verdict_names_its_reason() -> None:
    """A verdict without its justification is what the module replaces."""
    for c in extended_cases():
        r = evaluate(c.spec)
        if r.verdict is Verdict.NON_CONFORMANT:
            assert r.violated, c.case_id
        elif r.verdict is Verdict.INDETERMINATE:
            assert r.missing or r.contradictions, c.case_id


def test_advisory_rules_are_reported_even_when_conformant() -> None:
    by_id = {c.case_id: c for c in extended_cases()}
    for cid in ("x-mod-04", "x-mod-06", "x-conf-07", "x-num-08", "x-edge-08"):
        r = evaluate(by_id[cid].spec)
        assert r.verdict is Verdict.CONFORMANT and r.advisory, cid


# ---------------------------------------------------------------------------
# The harness: scoring, the stub, the comparison
# ---------------------------------------------------------------------------
def test_original_benchmark_still_scores_thirty_of_thirty() -> None:
    cases = build_benchmark()
    assert len(cases) == 30
    res = score(SymbolicReasoner(), cases)
    assert res["accuracy"] == 1.0 and res["false_conformant"] == 0


def test_stub_is_labelled_and_overconfident_on_the_extended_cases() -> None:
    """The stub is not a model. It never refuses, so it misses every
    INDETERMINATE case, and its results are flagged as a stub's."""
    res = score(StubReasoner(), extended_cases())
    assert res["is_stub"] is True and res["reasoner"] == "llm_only_STUB"
    assert res["correct_refusal_rate"] == 0.0
    assert res["false_conformant"] > 0


def test_score_metrics_on_a_constructed_reasoner() -> None:
    """The metrics, checked on a reasoner whose answers are known."""

    class AlwaysConformant:
        name = "always_conformant"
        is_stub = True

        def __call__(self, case: Case) -> object:
            return evaluate(Spec())  # an empty spec is CONFORMANT

    cases = extended_cases()
    res = score(AlwaysConformant(), cases)  # type: ignore[arg-type]
    n_c = sum(c.expected is Verdict.CONFORMANT for c in cases)
    n_n = sum(c.expected is Verdict.NON_CONFORMANT for c in cases)
    assert res["n"] == len(cases)
    assert res["accuracy"] == round(n_c / len(cases), 4)
    assert res["false_conformant"] == n_n and res["false_conformant_rate"] == 1.0
    assert res["correct_refusal_rate"] == 0.0 and res["over_refusal"] == 0
    assert res["coverage"] == 1.0
    assert sum(v["n"] for v in res["per_category"].values()) == len(cases)


def test_hybrid_with_an_extractor_is_not_a_stub() -> None:
    """With a real extractor (here core.extract, rule-based) the hybrid is
    flagged as not a stub, and its verdicts come from the extracted spec."""

    def extractor(prose: str) -> Spec:
        spec, _ = extract(prose)
        spec.measurements = {"latency": 91.0}
        return spec

    hybrid = HybridReasoner(extractor)
    assert hybrid.is_stub is False
    case = next(c for c in build_benchmark() if c.case_id == "unsat-01")
    assert hybrid(case).verdict is Verdict.NON_CONFORMANT
    assert HybridReasoner(None).is_stub is True


def test_run_comparison_writes_a_labelled_summary(tmp_path: Path) -> None:
    out = tmp_path / "b6.json"
    summary = run_comparison(out)
    on_disk = json.loads(out.read_text())
    assert on_disk == json.loads(json.dumps(summary))
    assert on_disk["cases"] == 30
    assert "stub" in on_disk["caveat"].lower()
    assert on_disk["variants"]["llm_only_STUB"]["is_stub"] is True
    assert on_disk["variants"]["symbolic_only"]["accuracy"] == 1.0
