"""B6: symbolic verification for conformance verdicts.

What the symbolic half is for
------------------------------
A language model asked whether a configuration satisfies a specification
produces a verdict and, if prompted, a justification. Both are fluent whether
or not they are sound, and the failure that matters in conformance work is the
confident FALSE CONFORMANT: a system declared compliant when a rule is
violated. That error is invisible in aggregate accuracy if the non-conformant
cases are rare, and it is the only error a conformance tool must not make
silently.

So the model's job here is extraction -- turning prose into propositions and
constraints -- and the verdict is decided by a solver whose answer is checked,
not generated. The solver is deterministic, auditable and complete over the
fragment it covers, so its verdict comes with a reason: a satisfying
assignment, a contradiction, or a named missing premise.

Three verdicts, not two
-----------------------
CONFORMANT, NON_CONFORMANT and INDETERMINATE. The third is not a hedge: it is
the correct answer when the premises do not decide the question, and a system
that collapses it into one of the other two is wrong in a way that looks like
confidence. `INDETERMINATE` carries what is missing, so the refusal is
justified rather than a shrug.

No external solver
------------------
The DPLL implementation here is small enough to read. `tests/
test_neurosym_solver.py` checks it against a truth-table reference that
shares no code with it -- exhaustively on every formula in two small families,
and on seeded random 3-SAT up to 12 variables -- and `research/tests/
test_neurosym.py` against `brute_force` below. A solver whose
correctness rests on a test that only tries cases it already passes would be
no better than the model it is checking.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar


class Verdict(str, Enum):
    CONFORMANT = "conformant"
    NON_CONFORMANT = "non_conformant"
    INDETERMINATE = "indeterminate"


class Modality(str, Enum):
    MANDATORY = "mandatory"
    RECOMMENDED = "recommended"
    OPTIONAL = "optional"
    PROHIBITED = "prohibited"


# ---------------------------------------------------------------------------
# Propositional layer
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Literal:
    name: str
    negated: bool = False

    def __neg__(self) -> Literal:
        return Literal(self.name, not self.negated)

    def __str__(self) -> str:
        return f"{'¬' if self.negated else ''}{self.name}"


@dataclass(frozen=True)
class Clause:
    """A disjunction of literals."""

    literals: tuple[Literal, ...]

    def __str__(self) -> str:
        return " ∨ ".join(str(lit) for lit in self.literals) or "⊥"


@dataclass
class Rule:
    """`antecedent -> consequent`, under a modality.

    A MANDATORY rule contributes a hard clause. A RECOMMENDED or OPTIONAL rule
    does not: violating a SHOULD is not non-conformance, and treating it as
    one is the most common way a conformance checker produces false
    non-conformant verdicts. They are recorded and reported separately.
    """

    rule_id: str
    antecedent: tuple[Literal, ...]
    consequent: Literal
    modality: Modality = Modality.MANDATORY
    source: str = ""

    def to_clauses(self) -> list[Clause]:
        if self.modality in (Modality.RECOMMENDED, Modality.OPTIONAL):
            return []
        head = self.consequent
        if self.modality is Modality.PROHIBITED:
            head = -head
        return [Clause((*[-a for a in self.antecedent], head))]


@dataclass
class NumericConstraint:
    """`variable op value`, checked over the rationals, not by the SAT core.

    `op` states the PERMITTED condition. A prohibition phrase is already
    folded into it: `extract` turns "shall not exceed 50" into `<= 50` with
    modality PROHIBITED. So a PROHIBITED numeric constraint is enforced
    exactly like a MANDATORY one (see `enforced`); only RECOMMENDED and
    OPTIONAL bounds are advisory.
    """

    constraint_id: str
    variable: str
    op: str  # <=, <, >=, >, ==, !=
    value: float
    modality: Modality = Modality.MANDATORY
    source: str = ""

    _OPS: ClassVar[dict[str, Callable[[float, float], bool]]] = {
        "<=": lambda a, b: a <= b,
        "<": lambda a, b: a < b,
        ">=": lambda a, b: a >= b,
        ">": lambda a, b: a > b,
        "==": lambda a, b: a == b,
        "!=": lambda a, b: a != b,
    }

    @property
    def enforced(self) -> bool:
        """True for a SHALL or SHALL NOT bound, false for SHOULD or MAY."""
        return self.modality in (Modality.MANDATORY, Modality.PROHIBITED)

    def holds(self, value: float) -> bool:
        try:
            return bool(self._OPS[self.op](value, self.value))
        except KeyError:
            raise ValueError(f"unknown operator {self.op!r}") from None

    def interval(self) -> tuple[float, float]:
        """The permitted range, for contradiction detection."""
        inf = math.inf
        return {
            "<=": (-inf, self.value),
            "<": (-inf, self.value),
            ">=": (self.value, inf),
            ">": (self.value, inf),
            "==": (self.value, self.value),
            "!=": (-inf, inf),
        }[self.op]


@dataclass
class Spec:
    """A specification: rules, numeric constraints and declared facts."""

    rules: list[Rule] = field(default_factory=list)
    numeric: list[NumericConstraint] = field(default_factory=list)
    facts: dict[str, bool] = field(default_factory=dict)
    measurements: dict[str, float] = field(default_factory=dict)

    def symbols(self) -> set[str]:
        s = set(self.facts)
        for r in self.rules:
            s.add(r.consequent.name)
            s.update(a.name for a in r.antecedent)
        return s


# ---------------------------------------------------------------------------
# DPLL
# ---------------------------------------------------------------------------
def _unit_propagate(
    clauses: list[Clause], assign: dict[str, bool]
) -> tuple[list[Clause] | None, dict[str, bool]]:
    assign = dict(assign)
    changed = True
    while changed:
        changed = False
        simplified: list[Clause] = []
        for c in clauses:
            lits = []
            satisfied = False
            for lit in c.literals:
                v = assign.get(lit.name)
                if v is None:
                    lits.append(lit)
                elif v != lit.negated:  # literal is true
                    satisfied = True
                    break
            if satisfied:
                continue
            if not lits:
                return None, assign  # empty clause: conflict
            simplified.append(Clause(tuple(lits)))
        clauses = simplified
        for c in clauses:
            if len(c.literals) == 1:
                lit = c.literals[0]
                assign[lit.name] = not lit.negated
                changed = True
                break
    return clauses, assign


def solve(
    clauses: list[Clause], symbols: Iterable[str], assume: dict[str, bool] | None = None
) -> tuple[bool, dict[str, bool]]:
    """DPLL. Returns (satisfiable, a satisfying assignment if any).

    Every symbol that occurs in `clauses` is branched on, whether or not the
    caller listed it in `symbols`. Branching only on the listed symbols made
    a formula over an unlisted symbol unsatisfiable by omission: with
    `symbols=[]`, `a ∨ b` came back UNSAT, because the search ran out of
    symbols to branch on while a clause was still open. `evaluate` always
    passes the full set, so no verdict was affected; a direct caller was.
    """
    symbols = sorted(set(symbols) | {lit.name for c in clauses for lit in c.literals})
    assign = dict(assume or {})

    def rec(cl: list[Clause], a: dict[str, bool]) -> tuple[bool, dict[str, bool]]:
        cl2, a2 = _unit_propagate(cl, a)
        if cl2 is None:
            return False, {}
        if not cl2:
            return True, a2
        unassigned = [s for s in symbols if s not in a2]
        if not unassigned:
            return (not cl2), a2
        pick = unassigned[0]
        for value in (True, False):
            ok, out = rec(cl2, {**a2, pick: value})
            if ok:
                return True, out
        return False, {}

    return rec(list(clauses), assign)


def brute_force(clauses: list[Clause], symbols: Iterable[str]) -> bool:
    """Reference implementation, for testing the solver against."""
    syms = sorted(set(symbols))
    for bits in itertools.product([False, True], repeat=len(syms)):
        a = dict(zip(syms, bits, strict=True))
        if all(any(a[lit.name] != lit.negated for lit in c.literals) for c in clauses):
            return True
    return False


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------
@dataclass
class Reasoning:
    verdict: Verdict
    reason: str
    violated: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    advisory: list[str] = field(default_factory=list)
    assignment: dict[str, bool] = field(default_factory=dict)
    trace: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "reason": self.reason,
            "violated": self.violated,
            "missing": self.missing,
            "contradictions": self.contradictions,
            "advisory": self.advisory,
            "assignment": self.assignment,
            "trace": self.trace,
        }


def _numeric_contradictions(cs: list[NumericConstraint]) -> list[str]:
    out = []
    by_var: dict[str, list[NumericConstraint]] = {}
    for c in cs:
        if c.enforced:
            by_var.setdefault(c.variable, []).append(c)
    for var, group in by_var.items():
        lo, hi = -math.inf, math.inf
        strict_lo = strict_hi = False
        for c in group:
            a, b = c.interval()
            if a > lo:
                lo, strict_lo = a, c.op == ">"
            elif a == lo and c.op == ">":
                strict_lo = True
            if b < hi:
                hi, strict_hi = b, c.op == "<"
            elif b == hi and c.op == "<":
                strict_hi = True
        # `!=` cannot empty an interval of the reals, except a single point.
        excluded_point = lo == hi and any(c.op == "!=" and c.value == lo for c in group)
        if lo > hi or (lo == hi and (strict_lo or strict_hi)) or excluded_point:
            out.append(
                f"{var}: constraints {[f'{c.op}{c.value}' for c in group]} "
                f"cannot be satisfied together (empty interval)"
            )
    return out


def _head(rule: Rule) -> Literal:
    """What a rule demands when it applies: its consequent, negated if prohibited."""
    return -rule.consequent if rule.modality is Modality.PROHIBITED else rule.consequent


def evaluate(spec: Spec) -> Reasoning:
    """Decide the verdict symbolically, with the reason attached."""
    trace: list[str] = []
    hard = [c for r in spec.rules for c in r.to_clauses()]
    advisory = [
        f"{r.rule_id} ({r.modality.value}): not enforced"
        for r in spec.rules
        if r.modality in (Modality.RECOMMENDED, Modality.OPTIONAL)
    ]
    trace.append(f"{len(spec.rules)} rules -> {len(hard)} hard clauses, {len(advisory)} advisory")

    contradictions = _numeric_contradictions(spec.numeric)

    # A spec whose own mandatory rules cannot all hold is contradictory,
    # independently of the facts: no configuration could ever comply.
    sat_spec, _ = solve(hard, spec.symbols())
    if not sat_spec:
        contradictions.append(
            "the mandatory rules are mutually unsatisfiable: no configuration "
            "can satisfy this specification"
        )
    trace.append(f"specification self-consistency: {'ok' if sat_spec else 'CONTRADICTORY'}")

    if contradictions:
        return Reasoning(
            Verdict.INDETERMINATE,
            "the specification contradicts itself",
            contradictions=contradictions,
            advisory=advisory,
            trace=trace,
        )

    # Numeric checks against measurements, with missing ones named.
    violated: list[str] = []
    missing: list[str] = []
    for c in spec.numeric:
        if c.variable not in spec.measurements:
            if c.enforced:
                missing.append(f"{c.constraint_id}: no measurement for {c.variable!r}")
            continue
        if not c.holds(spec.measurements[c.variable]):
            msg = (
                f"{c.constraint_id}: {c.variable}="
                f"{spec.measurements[c.variable]} violates "
                f"{c.op}{c.value}"
            )
            (violated if c.enforced else advisory).append(msg)
    trace.append(f"numeric: {len(violated)} violated, {len(missing)} missing")

    # Two mandatory rules with opposing heads contradict each other whenever
    # both of their antecedents hold. Satisfiability of the rules alone misses
    # this, because the rules are vacuously satisfied by making every
    # antecedent false.
    #
    # The antecedents need not be the same. "If p, x is required" and "if q,
    # x is prohibited" with p and q both declared is the same situation as
    # one antecedent and two opposing consequents: no configuration with
    # these premises can comply, so no configuration is at fault, and the
    # verdict is INDETERMINATE like every other self-contradiction. Comparing
    # only identical antecedent sets reported this shape as NON_CONFORMANT.
    def _holds(antecedent: tuple[Literal, ...]) -> bool:
        return all(spec.facts.get(lit.name) == (not lit.negated) for lit in antecedent)

    for i, a in enumerate(spec.rules):
        for b in spec.rules[i + 1 :]:
            if a.modality not in (Modality.MANDATORY, Modality.PROHIBITED):
                continue
            if b.modality not in (Modality.MANDATORY, Modality.PROHIBITED):
                continue
            ca, cb = _head(a), _head(b)
            if ca == -cb and _holds(a.antecedent) and _holds(b.antecedent):
                contradictions.append(
                    f"{a.rule_id} and {b.rule_id} require {ca} and {cb} "
                    f"under premises that the declared facts both satisfy: "
                    f"no configuration with these premises can satisfy both"
                )
    if contradictions:
        return Reasoning(
            Verdict.INDETERMINATE,
            "the specification contradicts itself",
            contradictions=contradictions,
            advisory=advisory,
            trace=trace,
        )

    # Propositional: are the facts consistent with the mandatory rules, and
    # do the rules force anything the facts contradict?
    assumed = dict(spec.facts)
    sat, model = solve(hard, spec.symbols(), assume=assumed)
    if not sat:
        # Which rule fails under the declared facts?
        for r in spec.rules:
            if r.modality not in (Modality.MANDATORY, Modality.PROHIBITED):
                continue
            s, _ = solve(r.to_clauses(), spec.symbols(), assume=assumed)
            if not s:
                violated.append(f"{r.rule_id}: violated by the declared facts")
        if not violated:
            violated.append(
                "the declared facts violate the rules jointly, "
                "though no single rule is violated alone"
            )
    trace.append(f"propositional: {'consistent' if sat else 'VIOLATED'}")

    # ENTAILMENT, not satisfiability. This is the distinction the whole
    # module turns on, and getting it wrong produced exactly the error it
    # exists to prevent: the solver satisfied an unmet requirement by
    # INVENTING the missing fact, and returned CONFORMANT. Measured on the
    # benchmark before the fix: 0/4 on ambiguous cases, every one a false
    # conformant.
    #
    # Satisfiable means "some configuration complies". Conformant means "the
    # DECLARED configuration complies". A requirement is met only if the
    # declared facts ENTAIL its consequent -- that is, if facts ∧ rules ∧
    # ¬consequent is unsatisfiable. A consequent that is merely consistent
    # with the facts is undecided, and undecided is INDETERMINATE.
    for r in spec.rules:
        if r.modality not in (Modality.MANDATORY, Modality.PROHIBITED):
            continue
        goal = -r.consequent if r.modality is Modality.PROHIBITED else r.consequent
        # DISCHARGED: the rule holds in every configuration consistent with
        # the declared facts -- a premise is declared false, the consequent
        # is declared to hold, or the condition can never hold (A ∧ ¬A) or
        # contains the consequent (X → X). Formally, the declared facts with
        # the whole condition and ¬goal are unsatisfiable. Only declared
        # facts are used, never another rule, so no obligation counts as
        # evidence. Checking this before the undeclared premises matters: a
        # rule with a false premise used to be reported as undecided merely
        # because ANOTHER of its premises was unknown.
        violation = [Clause((lit,)) for lit in (*r.antecedent, -goal)]
        if not solve(violation, spec.symbols(), assume=dict(spec.facts))[0]:
            continue
        ante_unknown = [a.name for a in r.antecedent if a.name not in spec.facts]
        if ante_unknown:
            missing.append(
                f"{r.rule_id}: premises {ante_unknown} are "
                f"undetermined, so the rule neither applies nor "
                f"is discharged"
            )
            continue
        # Every premise is declared and none is false (that case was
        # discharged above), so the rule applies.
        # The rule under test is excluded from the premises. Including it
        # would make every requirement entail itself -- the rule says X, so
        # X follows -- and the verdict would be CONFORMANT for any
        # requirement whatsoever, including ones nothing has established.
        # That was the second form of the same error: ambiguous cases scored
        # 0/4, every one a false conformant.
        #
        # For the same reason, no OTHER rule demanding the same thing is a
        # premise either. A requirement stated twice -- the same SHALL in two
        # sections, or under two different applicable conditions -- would
        # otherwise establish itself: each copy is entailed by the other, and
        # the verdict was CONFORMANT with the fact never declared. An
        # obligation is not evidence that it has been met.
        others = [
            c
            for other in spec.rules
            if other is not r and _head(other) != goal
            for c in other.to_clauses()
        ]
        entailed = not solve([*others, Clause((-goal,))], spec.symbols(), assume=assumed)[0]
        if not entailed:
            refuted = not solve([*others, Clause((goal,))], spec.symbols(), assume=assumed)[0]
            if refuted:
                if not any(r.rule_id in v for v in violated):
                    violated.append(f"{r.rule_id}: the declared facts refute {goal}")
            else:
                missing.append(
                    f"{r.rule_id}: {goal} is neither established nor refuted by the declared facts"
                )

    if violated:
        return Reasoning(
            Verdict.NON_CONFORMANT,
            f"{len(violated)} mandatory requirement(s) violated",
            violated=violated,
            missing=missing,
            advisory=advisory,
            assignment=model,
            trace=trace,
        )
    if missing:
        return Reasoning(
            Verdict.INDETERMINATE,
            f"{len(missing)} premise(s) missing: the evidence does not decide the question",
            missing=missing,
            advisory=advisory,
            assignment=model,
            trace=trace,
        )
    return Reasoning(
        Verdict.CONFORMANT,
        "every mandatory requirement is satisfied by the declared facts and measurements",
        advisory=advisory,
        assignment=model,
        trace=trace,
    )


# ---------------------------------------------------------------------------
# Extraction: prose -> Spec. Deliberately conservative.
# ---------------------------------------------------------------------------
_NUM = re.compile(
    r"(?P<var>[a-z_][a-z_ ]*?)\s*(?P<op><=|>=|<|>|==|!=|"
    r"(?:shall|must|should|may)(?: not)? exceed|"
    r"(?:shall|must|should|may) be at least|"
    r"(?:shall|must|should|may) be below|"
    r"(?:shall|must|should|may) be exactly)\s*"
    r"(?P<val>-?\d+(?:\.\d+)?)",
    re.I,
)


def _phrase_op(phrase: str) -> str:
    """Map a modal phrase to its operator.

    The modality (shall/should/may) is decided separately, from the sentence;
    here only the comparison matters. Keying on the full phrase meant
    "should not exceed" fell through unparsed while "shall not exceed"
    parsed -- a silent gap that turned an advisory bound into no bound at all.
    """
    p = phrase.strip().lower()
    if p in ("<=", ">=", "<", ">", "==", "!="):
        return p
    if "not exceed" in p:
        return "<="
    if "at least" in p:
        return ">="
    if "below" in p:
        return "<"
    if "exactly" in p:
        return "=="
    if "exceed" in p:
        return ">"
    raise ValueError(f"unmapped comparison phrase {phrase!r}")


def extract(text: str, *, prefix: str = "r") -> tuple[Spec, list[str]]:
    """Rule-based extraction. Returns the spec and what it could not parse.

    Conservative on purpose: a sentence it cannot parse goes into
    `unparsed` and contributes nothing, so an extraction gap becomes an
    INDETERMINATE verdict rather than a silently incomplete CONFORMANT one.
    """
    spec = Spec()
    unparsed: list[str] = []
    for i, raw in enumerate(s.strip() for s in re.split(r"(?<=[.;])\s+", text) if s.strip()):
        low = raw.lower()
        mod = (
            Modality.PROHIBITED
            if (" shall not " in f" {low} " or " must not " in f" {low} ")
            else Modality.MANDATORY
            if (" shall " in f" {low} " or " must " in f" {low} ")
            else Modality.RECOMMENDED
            if " should " in f" {low} "
            else Modality.OPTIONAL
            if " may " in f" {low} "
            else None
        )
        if mod is None:
            unparsed.append(raw)
            continue
        m = _NUM.search(low)
        if m:
            op = _phrase_op(m.group("op"))
            spec.numeric.append(
                NumericConstraint(
                    constraint_id=f"{prefix}{i}",
                    variable=m.group("var").strip(),
                    op=op,
                    value=float(m.group("val")),
                    modality=mod,
                    source=raw,
                )
            )
        else:
            unparsed.append(raw)
    return spec, unparsed
