"""Neuro-symbolic conformance checking (B6), as a library module.

PROMOTED, NOT DUPLICATED. This code was written and validated under
`research/neurosym/` -- 30 of 30 hand-written cases, including the ambiguous
category that only passes once entailment replaces satisfiability. It stayed
unreachable from anything that installs Vidimus, because pyproject packages
`src/vidimus` alone, so Spec Conformance could not import a solver that
already worked. `research/neurosym/` now re-exports from here: one source of
truth, and the research suite keeps running against the same code.

WHAT THE SOLVER DECIDES, AND WHAT IT DOES NOT. `evaluate` answers whether a
specification ENTAILS a requirement -- whether every model of the spec
satisfies it. That is not satisfiability: a requirement merely consistent with
the spec is not required by it, and reading one as the other turns every
ambiguous case into a false "conformant". The rule under test is excluded from
the premises, or it would entail its own consequent.

A verdict here is a statement about the extracted logical form, never about
the implementation. Extraction from specification prose is lossy, and
`extract` returns the clauses it could not parse so a caller can see what the
verdict did not cover.
"""

from vidimus.neurosym.core import (
    Clause,
    Literal,
    Modality,
    NumericConstraint,
    Reasoning,
    Rule,
    Spec,
    Verdict,
    brute_force,
    evaluate,
    extract,
    solve,
)

__all__ = [
    "Clause",
    "Literal",
    "Modality",
    "NumericConstraint",
    "Reasoning",
    "Rule",
    "Spec",
    "Verdict",
    "brute_force",
    "evaluate",
    "extract",
    "solve",
]
