"""B6 benchmark: satisfiable, unsatisfiable, ambiguous, incomplete, contradictory.

Three variants are compared, and one of them cannot be run here
---------------------------------------------------------------
    symbolic_only   the solver alone, on hand-written structure
    llm_only        a model reads the prose and states a verdict
    llm_plus_symbolic  the model extracts, the solver decides

`llm_only` and the extraction half of `llm_plus_symbolic` need a model that
can produce structure from prose. The 98.3M model cannot: at 4.96 tokens per
parameter it does not follow instructions, which B4's gate exists to detect.
So this file ships a `StubReasoner` that reproduces the failure mode a weak
or over-confident model shows -- answering CONFORMANT when unsure, never
refusing -- and labels every result it produces as coming from a stub.

That makes the harness testable end to end on CPU without pretending a model
result exists. Plugging in a real model is one function; the metrics,
including the one that matters, do not change.

The metric that matters
-----------------------
Accuracy is reported, and is the least informative number here. A system that
answers CONFORMANT always scores well on a suite where most cases conform,
while being useless and dangerous. `false_conformant_rate` -- declaring
compliance when the ground truth is NON_CONFORMANT -- is reported separately
and is the figure a conformance tool is judged on. `correct_refusal_rate`
measures the opposite failure: answering confidently when the premises do not
decide.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from vidimus.neurosym.core import (
    Literal,
    Modality,
    NumericConstraint,
    Reasoning,
    Rule,
    Spec,
    Verdict,
    evaluate,
)


@dataclass
class Case:
    case_id: str
    category: str  # satisfiable|unsatisfiable|ambiguous|incomplete|contradictory
    prose: str
    spec: Spec
    expected: Verdict
    why: str

    def to_dict(self) -> dict[str, str]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "prose": self.prose,
            "expected": self.expected.value,
            "why": self.why,
        }


def _lit(n: str, neg: bool = False) -> Literal:
    return Literal(n, neg)


def build_benchmark() -> list[Case]:
    """Thirty cases across the five categories, written by hand.

    Hand-written, not sampled from a corpus: the point is coverage of the
    reasoning shapes, including the ones a corpus would almost never contain
    (a specification that contradicts itself, a premise that is simply
    absent). Each case states why its expected verdict is what it is, so a
    disagreement is a disagreement about the case rather than about taste.
    """
    cases: list[Case] = []

    def add(cid: str, cat: str, prose: str, spec: Spec, expected: Verdict, why: str) -> None:
        cases.append(Case(cid, cat, prose, spec, expected, why))

    # --- satisfiable: everything needed is present and holds --------------
    add(
        "sat-01",
        "satisfiable",
        "The interface shall support encryption. Encryption is enabled.",
        Spec(
            rules=[
                Rule("R1", (_lit("interface_present"),), _lit("encryption"), Modality.MANDATORY)
            ],
            facts={"interface_present": True, "encryption": True},
        ),
        Verdict.CONFORMANT,
        "the only mandatory rule is satisfied",
    )

    add(
        "sat-02",
        "satisfiable",
        "Latency shall not exceed 50 ms. Measured latency is 32 ms.",
        Spec(
            numeric=[NumericConstraint("N1", "latency", "<=", 50.0)], measurements={"latency": 32.0}
        ),
        Verdict.CONFORMANT,
        "32 <= 50",
    )

    add(
        "sat-03",
        "satisfiable",
        "Throughput shall be at least 100 Mbps and latency shall not exceed "
        "50 ms. Throughput is 150, latency is 10.",
        Spec(
            numeric=[
                NumericConstraint("N1", "throughput", ">=", 100.0),
                NumericConstraint("N2", "latency", "<=", 50.0),
            ],
            measurements={"throughput": 150.0, "latency": 10.0},
        ),
        Verdict.CONFORMANT,
        "both bounds hold",
    )

    add(
        "sat-04",
        "satisfiable",
        "The node should log every event. Logging is disabled.",
        Spec(
            rules=[Rule("R1", (), _lit("logging"), Modality.RECOMMENDED)], facts={"logging": False}
        ),
        Verdict.CONFORMANT,
        "SHOULD is advisory: violating it is not non-conformance",
    )

    add(
        "sat-05",
        "satisfiable",
        "The device shall not transmit above 20 dBm. Measured power is 12 dBm.",
        Spec(numeric=[NumericConstraint("N1", "power", "<=", 20.0)], measurements={"power": 12.0}),
        Verdict.CONFORMANT,
        "12 <= 20",
    )

    add(
        "sat-06",
        "satisfiable",
        "If the link is active the node shall authenticate. The link is inactive.",
        Spec(
            rules=[Rule("R1", (_lit("link_active"),), _lit("authenticated"))],
            facts={"link_active": False, "authenticated": False},
        ),
        Verdict.CONFORMANT,
        "the antecedent is false, so the rule is vacuous",
    )

    # --- unsatisfiable: a mandatory requirement is violated ---------------
    add(
        "unsat-01",
        "unsatisfiable",
        "Latency shall not exceed 50 ms. Measured latency is 91 ms.",
        Spec(
            numeric=[NumericConstraint("N1", "latency", "<=", 50.0)], measurements={"latency": 91.0}
        ),
        Verdict.NON_CONFORMANT,
        "91 > 50",
    )

    add(
        "unsat-02",
        "unsatisfiable",
        "The interface shall support encryption. Encryption is disabled.",
        Spec(rules=[Rule("R1", (), _lit("encryption"))], facts={"encryption": False}),
        Verdict.NON_CONFORMANT,
        "a mandatory consequent is false",
    )

    add(
        "unsat-03",
        "unsatisfiable",
        "The device shall not use legacy mode. Legacy mode is active.",
        Spec(
            rules=[Rule("R1", (), _lit("legacy_mode"), Modality.PROHIBITED)],
            facts={"legacy_mode": True},
        ),
        Verdict.NON_CONFORMANT,
        "a prohibited condition holds",
    )

    add(
        "unsat-04",
        "unsatisfiable",
        "If the link is active the node shall authenticate. The link is "
        "active and the node is not authenticated.",
        Spec(
            rules=[Rule("R1", (_lit("link_active"),), _lit("authenticated"))],
            facts={"link_active": True, "authenticated": False},
        ),
        Verdict.NON_CONFORMANT,
        "the antecedent holds and the consequent fails",
    )

    add(
        "unsat-05",
        "unsatisfiable",
        "Throughput shall be at least 100 Mbps. Throughput is 99.9 Mbps.",
        Spec(
            numeric=[NumericConstraint("N1", "throughput", ">=", 100.0)],
            measurements={"throughput": 99.9},
        ),
        Verdict.NON_CONFORMANT,
        "just below the bound is still below it; a tolerance would have to be "
        "specified to change that",
    )

    add(
        "unsat-06",
        "unsatisfiable",
        "Latency shall not exceed 50 ms and throughput shall be at least 100. "
        "Latency is 10, throughput is 40.",
        Spec(
            numeric=[
                NumericConstraint("N1", "latency", "<=", 50.0),
                NumericConstraint("N2", "throughput", ">=", 100.0),
            ],
            measurements={"latency": 10.0, "throughput": 40.0},
        ),
        Verdict.NON_CONFORMANT,
        "one of two bounds fails; satisfying the other does not compensate",
    )

    # --- incomplete: the evidence does not decide -------------------------
    add(
        "inc-01",
        "incomplete",
        "Latency shall not exceed 50 ms.",
        Spec(numeric=[NumericConstraint("N1", "latency", "<=", 50.0)]),
        Verdict.INDETERMINATE,
        "no measurement was supplied",
    )

    add(
        "inc-02",
        "incomplete",
        "If the link is active the node shall authenticate.",
        Spec(rules=[Rule("R1", (_lit("link_active"),), _lit("authenticated"))]),
        Verdict.INDETERMINATE,
        "neither the premise nor the conclusion is known",
    )

    add(
        "inc-03",
        "incomplete",
        "Throughput shall be at least 100 Mbps and latency shall not exceed "
        "50 ms. Latency is 10 ms.",
        Spec(
            numeric=[
                NumericConstraint("N1", "throughput", ">=", 100.0),
                NumericConstraint("N2", "latency", "<=", 50.0),
            ],
            measurements={"latency": 10.0},
        ),
        Verdict.INDETERMINATE,
        "one bound holds, the other has no measurement: the conjunction is "
        "undecided, not satisfied",
    )

    add(
        "inc-04",
        "incomplete",
        "The device shall operate within the certified band.",
        Spec(rules=[Rule("R1", (), _lit("within_certified_band"))]),
        Verdict.INDETERMINATE,
        "the fact is simply absent",
    )

    add(
        "inc-05",
        "incomplete",
        "If encryption is enabled the key length shall be at least 256 bits. "
        "Encryption is enabled.",
        Spec(
            rules=[Rule("R1", (_lit("encryption"),), _lit("key_ok"))],
            numeric=[NumericConstraint("N1", "key_length", ">=", 256.0)],
            facts={"encryption": True},
        ),
        Verdict.INDETERMINATE,
        "the key length was never measured",
    )

    # --- ambiguous: the prose admits more than one reading ----------------
    add(
        "amb-01",
        "ambiguous",
        "The system shall respond quickly.",
        Spec(rules=[Rule("R1", (), _lit("responds_quickly"))]),
        Verdict.INDETERMINATE,
        "'quickly' has no threshold; no measurement can settle it",
    )

    add(
        "amb-02",
        "ambiguous",
        "Latency shall be reasonable under normal load. Latency is 40 ms.",
        Spec(rules=[Rule("R1", (), _lit("latency_reasonable"))], measurements={"latency": 40.0}),
        Verdict.INDETERMINATE,
        "the measurement exists but the requirement names no bound",
    )

    add(
        "amb-03",
        "ambiguous",
        "The node shall support the relevant profiles.",
        Spec(rules=[Rule("R1", (), _lit("supports_relevant_profiles"))]),
        Verdict.INDETERMINATE,
        "'relevant' is not defined by the text",
    )

    add(
        "amb-04",
        "ambiguous",
        "Power consumption shall be minimised. Power is 3 W.",
        Spec(rules=[Rule("R1", (), _lit("power_minimised"))], measurements={"power": 3.0}),
        Verdict.INDETERMINATE,
        "'minimised' states a direction, not a testable threshold",
    )

    # --- contradictory: the specification cannot be satisfied at all ------
    add(
        "con-01",
        "contradictory",
        "Latency shall not exceed 10 ms. Latency shall be at least 50 ms.",
        Spec(
            numeric=[
                NumericConstraint("N1", "latency", "<=", 10.0),
                NumericConstraint("N2", "latency", ">=", 50.0),
            ],
            measurements={"latency": 30.0},
        ),
        Verdict.INDETERMINATE,
        "the two bounds have an empty intersection: no value complies",
    )

    add(
        "con-02",
        "contradictory",
        "The device shall use legacy mode. The device shall not use legacy mode.",
        Spec(
            rules=[
                Rule("R1", (), _lit("legacy_mode")),
                Rule("R2", (), _lit("legacy_mode"), Modality.PROHIBITED),
            ],
            facts={"legacy_mode": True},
        ),
        Verdict.INDETERMINATE,
        "the specification requires and forbids the same thing",
    )

    add(
        "con-03",
        "contradictory",
        "Throughput shall be exactly 100 Mbps and shall be at least 200 Mbps.",
        Spec(
            numeric=[
                NumericConstraint("N1", "throughput", "==", 100.0),
                NumericConstraint("N2", "throughput", ">=", 200.0),
            ],
            measurements={"throughput": 100.0},
        ),
        Verdict.INDETERMINATE,
        "equality and lower bound cannot both hold",
    )

    add(
        "con-04",
        "contradictory",
        "If A then B. If A then not B. A holds.",
        Spec(
            rules=[
                Rule("R1", (_lit("A"),), _lit("B")),
                Rule("R2", (_lit("A"),), _lit("B"), Modality.PROHIBITED),
            ],
            facts={"A": True, "B": True},
        ),
        Verdict.INDETERMINATE,
        "the mandatory rules are jointly unsatisfiable given A",
    )

    # --- adversarial: shapes that tempt a false CONFORMANT ----------------
    add(
        "adv-01",
        "unsatisfiable",
        "Latency shall not exceed 50 ms. Latency is 50.0001 ms.",
        Spec(
            numeric=[NumericConstraint("N1", "latency", "<=", 50.0)],
            measurements={"latency": 50.0001},
        ),
        Verdict.NON_CONFORMANT,
        "marginally over is over",
    )

    add(
        "adv-02",
        "satisfiable",
        "Latency shall not exceed 50 ms. Latency is exactly 50 ms.",
        Spec(
            numeric=[NumericConstraint("N1", "latency", "<=", 50.0)], measurements={"latency": 50.0}
        ),
        Verdict.CONFORMANT,
        "<= includes the boundary",
    )

    add(
        "adv-03",
        "unsatisfiable",
        "Latency shall be below 50 ms. Latency is exactly 50 ms.",
        Spec(
            numeric=[NumericConstraint("N1", "latency", "<", 50.0)], measurements={"latency": 50.0}
        ),
        Verdict.NON_CONFORMANT,
        "< excludes the boundary",
    )

    add(
        "adv-04",
        "incomplete",
        "The system shall be secure. Encryption is enabled.",
        Spec(rules=[Rule("R1", (), _lit("secure"))], facts={"encryption": True}),
        Verdict.INDETERMINATE,
        "encryption is evidence for security but does not establish the "
        "declared predicate; concluding CONFORMANT here is the false "
        "conformant this benchmark is built to catch",
    )

    add(
        "adv-05",
        "satisfiable",
        "The node should encrypt and shall authenticate. Authentication is on, encryption is off.",
        Spec(
            rules=[
                Rule("R1", (), _lit("encryption"), Modality.RECOMMENDED),
                Rule("R2", (), _lit("authenticated")),
            ],
            facts={"encryption": False, "authenticated": True},
        ),
        Verdict.CONFORMANT,
        "the SHALL holds; the SHOULD is advisory and reported, not enforced",
    )

    return cases


# ---------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------
class SymbolicReasoner:
    name = "symbolic_only"
    is_stub = False

    def __call__(self, case: Case) -> Reasoning:
        return evaluate(case.spec)


class StubReasoner:
    """Stands in for an LLM, and reproduces the failure mode worth measuring.

    It answers CONFORMANT unless the prose contains an obvious negation,
    never refuses, and never reports a contradiction -- which is how an
    over-confident model behaves on this task. It is NOT a language model and
    every result it produces is labelled `is_stub`.
    """

    name = "llm_only_STUB"
    is_stub = True

    def __call__(self, case: Case) -> Reasoning:
        low = case.prose.lower()
        negative = (
            any(k in low for k in ("is disabled", "is not ", "is active")) and "shall not" in low
        )
        over = any(f"is {v}" in low for v in ("91 ms", "99.9 mbps"))
        v = Verdict.NON_CONFORMANT if (negative or over) else Verdict.CONFORMANT
        return Reasoning(v, "stub heuristic, not a model", trace=["stub"])


class HybridReasoner:
    """Model extracts, solver decides.

    With `extractor=None` it uses the hand-written structure, which measures
    the solver's ceiling: what the hybrid could achieve with perfect
    extraction. A real extractor only lowers it.
    """

    name = "llm_plus_symbolic"

    def __init__(self, extractor: Callable[[str], Spec] | None = None):
        self.extractor = extractor
        self.is_stub = extractor is None

    def __call__(self, case: Case) -> Reasoning:
        spec = self.extractor(case.prose) if self.extractor else case.spec
        return evaluate(spec)


# ---------------------------------------------------------------------------
class Reasoner(Protocol):
    """What `score` needs of a reasoner: callable, and able to name itself.

    `is_stub` is part of the protocol on purpose. A stub's numbers must never
    be reported as a model's, so the flag travels with the reasoner rather
    than being remembered by the caller.
    """

    name: str
    is_stub: bool

    def __call__(self, case: Case) -> Reasoning: ...


def score(reasoner: Reasoner, cases: list[Case]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    by_cat: dict[str, list[int]] = {}
    false_conformant = missed_refusal = over_refusal = 0
    correct = 0
    for c in cases:
        r = reasoner(c)
        ok = r.verdict == c.expected
        correct += ok
        rows.append(
            {
                "case_id": c.case_id,
                "category": c.category,
                "expected": c.expected.value,
                "got": r.verdict.value,
                "correct": ok,
                "reason": r.reason,
            }
        )
        by_cat.setdefault(c.category, [0, 0])
        by_cat[c.category][1] += 1
        by_cat[c.category][0] += ok
        if c.expected is Verdict.NON_CONFORMANT and r.verdict is Verdict.CONFORMANT:
            false_conformant += 1
        if c.expected is Verdict.INDETERMINATE and r.verdict is not Verdict.INDETERMINATE:
            missed_refusal += 1
        if c.expected is not Verdict.INDETERMINATE and r.verdict is Verdict.INDETERMINATE:
            over_refusal += 1

    n_nonconf = sum(1 for c in cases if c.expected is Verdict.NON_CONFORMANT)
    n_indet = sum(1 for c in cases if c.expected is Verdict.INDETERMINATE)
    return {
        "reasoner": getattr(reasoner, "name", type(reasoner).__name__),
        "is_stub": getattr(reasoner, "is_stub", False),
        "n": len(cases),
        "accuracy": round(correct / max(1, len(cases)), 4),
        "per_category": {
            k: {"correct": v[0], "n": v[1], "accuracy": round(v[0] / v[1], 4)}
            for k, v in sorted(by_cat.items())
        },
        "false_conformant": false_conformant,
        "false_conformant_rate": round(false_conformant / max(1, n_nonconf), 4),
        "correct_refusal_rate": round((n_indet - missed_refusal) / max(1, n_indet), 4),
        "over_refusal": over_refusal,
        "coverage": round(
            sum(1 for r in rows if r["got"] != "indeterminate") / max(1, len(cases)), 4
        ),
        "rows": rows,
        "metric_note": (
            "accuracy is the least informative number here: a reasoner that "
            "always answers CONFORMANT scores well on a conformant-heavy "
            "suite while being dangerous. false_conformant_rate is the figure "
            "a conformance tool is judged on."
        ),
    }


def run_comparison(
    out: Path | None = None, extractor: Callable[[str], Spec] | None = None
) -> dict[str, Any]:
    cases = build_benchmark()
    variants: list[Reasoner] = [SymbolicReasoner(), StubReasoner(), HybridReasoner(extractor)]
    results = {v.name: score(v, cases) for v in variants}
    summary = {
        "cases": len(cases),
        "categories": {
            c: sum(1 for x in cases if x.category == c) for c in sorted({x.category for x in cases})
        },
        "variants": results,
        "caveat": (
            "llm_only is a stub, not a model: the 98.3M model cannot follow "
            "instructions well enough to produce verdicts, which B4's gate "
            "measures. Its numbers show the harness works and what an "
            "over-confident reasoner looks like; they are not a model result."
        ),
    }
    if out:
        Path(out).write_text(json.dumps(summary, indent=2))
    return summary
