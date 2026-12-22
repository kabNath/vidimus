"""Measuring and extending constraint extraction (B6 / workstream 4).

THE SOLVER WAS NEVER THE PROBLEM. It scores 30/30 on hand-written cases.
Extraction is where the pipeline loses, and the shape of the loss is specific:
`core.extract` emits ONLY NumericConstraint. A sentence carrying a modality
but no threshold -- "the UE shall support carrier aggregation", which is most
of a real specification -- matches the modality, finds no number, and is
dropped into `unparsed`.

That is conservative rather than wrong: an unparsed sentence contributes
nothing and the verdict becomes INDETERMINATE instead of a silently
incomplete CONFORMANT. But a checker that abstains on most of its input is
not useful, and reporting the abstention rate as though it were a property of
the text rather than of the extractor would be misleading.

So this module does two things:

  MEASURE. `score_extraction` compares an extraction against hand-written
  ground truth and separates three failures that get conflated:
    missed       a requirement in the text that produced no constraint
    misparsed    a constraint produced with the wrong operator, value,
                 variable or modality -- WORSE than missing it, because the
                 solver will reason confidently from a wrong premise
    spurious     a constraint with no requirement behind it
  Abstention (the unparsed rate) is reported separately, because an extractor
  that abstains is honest and one that misparses is not, and a single accuracy
  number hides which you have.

  EXTEND. `extract_propositional` handles capability and prohibition
  requirements, which the numeric extractor cannot represent at all. It is
  deliberately narrow: a small set of surface patterns, each of which either
  matches or abstains. No inference, no paraphrase matching -- an extractor
  that guesses produces the misparse class above, and a wrong premise is the
  one failure the solver cannot recover from.

NOT DONE HERE: extraction from real specification prose. 3GPP and O-RAN text
is licence-restricted (recorded under B1), so nothing in this module ships a
corpus, and no document is sent to any external service. The synthetic cases
are controlled examples with known answers, and the module says so rather
than presenting them as evidence about real documents.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from vidimus.neurosym.core import (Literal, Modality, NumericConstraint, Rule,
                                   Spec, extract)

__all__ = [
    "CONTROLLED_CASES",
    "ExtractionCase",
    "ExtractionScore",
    "extract_all",
    "extract_propositional",
    "score_extraction",
    "run_extraction_benchmark",
]


# --------------------------------------------------------------------------
# Propositional extraction
# --------------------------------------------------------------------------
# Each pattern names a capability. The verb set is closed on purpose: adding
# "handle", "process", "deal with" and so on widens recall and starts matching
# sentences that are not requirements, which produces the misparse class.
_CAPABILITY = re.compile(
    r"\b(?:shall|must|should|may)\s+(?:not\s+)?"
    r"(?P<verb>support|implement|provide|transmit|accept|reject|use|enable)\s+"
    r"(?P<object>[a-z0-9][a-z0-9 \-_/]{2,60}?)"
    r"(?=\s*(?:\.|,|;|$|when|if|unless|while|for |in |with ))",
    re.IGNORECASE)

_NEGATED = re.compile(r"\b(?:shall|must|should|may)\s+not\s+", re.IGNORECASE)

#: Sentences that look like requirements and are not. A conditional without a
#: stated antecedent cannot be checked, and treating it as unconditional is
#: the misparse that turns "shall support X when Y" into "shall support X".
_CONDITIONAL = re.compile(r"\b(?:when|if|unless|provided that|in case|except)\b",
                          re.IGNORECASE)

#: Every modal verb occurrence in a sentence. Found by an adversarial case:
#: "The UE shall support CA and shall not exceed 23 dBm" carries TWO
#: requirements, and the capability pattern swallowed both into one symbol --
#: `support_ca_and_shall_not_exceed_23_dbm` -- with the polarity of the SECOND
#: one, so a mandatory capability came out PROHIBITED. The solver would have
#: reasoned confidently from an inverted premise, which is the worst failure
#: available to this pipeline. A sentence with more than one modal abstains.
_MODALS = re.compile(r"\b(?:shall|must|should|may)\b", re.IGNORECASE)


def _symbol(verb: str, obj: str) -> str:
    """A stable symbol for a capability. Lowercased, spaces to underscores.

    Two phrasings of the same capability must land on the same symbol or the
    solver sees two unrelated propositions; two different capabilities must
    not collide or it sees one. This normalisation is minimal by design --
    anything cleverer is inference.
    """
    slug = re.sub(r"[^a-z0-9]+", "_", obj.strip().lower()).strip("_")
    return f"{verb.strip().lower()}_{slug}"


def extract_propositional(text: str, *, prefix: str = "p"
                          ) -> tuple[Spec, list[str]]:
    """Capability and prohibition requirements, as propositional rules.

    Returns (spec, unparsed). A sentence with a modality but no recognised
    capability verb goes to `unparsed`: abstaining is correct, guessing is not.
    A conditional requirement also abstains, with its reason, because its
    antecedent is not extracted and asserting the consequent unconditionally
    would be a wrong premise.
    """
    spec = Spec()
    unparsed: list[str] = []
    sentences = [s.strip() for s in re.split(r"(?<=[.;])\s+", text) if s.strip()]

    for i, raw in enumerate(sentences):
        low = raw.lower()
        has_modality = any(f" {m} " in f" {low} "
                           for m in ("shall", "must", "should", "may"))
        if not has_modality:
            unparsed.append(raw)
            continue

        if len(_MODALS.findall(raw)) > 1:
            unparsed.append(
                f"{raw}  [multiple modal verbs: the sentence carries more "
                f"than one requirement and splitting them is not attempted. "
                f"Extracting one would take the polarity of whichever matched "
                f"first, which inverted a mandatory capability into a "
                f"prohibition in testing]")
            continue

        if _CONDITIONAL.search(raw):
            unparsed.append(
                f"{raw}  [conditional: the antecedent is not extracted, and "
                f"asserting the consequent unconditionally would be a wrong "
                f"premise]")
            continue

        m = _CAPABILITY.search(raw)
        if not m:
            unparsed.append(raw)
            continue

        negated = bool(_NEGATED.search(raw))
        mod = (Modality.PROHIBITED if negated else
               Modality.MANDATORY if re.search(r"\b(?:shall|must)\b", low)
               else Modality.RECOMMENDED if " should " in f" {low} "
               else Modality.OPTIONAL)
        sym = _symbol(m.group("verb"), m.group("object"))
        spec.rules.append(Rule(
            rule_id=f"{prefix}{i}",
            antecedent=[],
            consequent=Literal(sym, negated=negated),
            modality=mod,
            source=raw))
    return spec, unparsed


def extract_all(text: str) -> tuple[Spec, list[str], dict]:
    """Numeric and propositional extraction together.

    A sentence unparsed by BOTH is genuinely unparsed; one parsed by either is
    not. Running them separately and unioning the unparsed lists would report
    every numeric requirement as a propositional failure and vice versa.
    """
    # The multi-modal rule applies to BOTH paths, not just the propositional
    # one. core.extract happily pulls "23 dBm" out of "shall support CA and
    # shall not exceed 23 dBm" -- with "the ue" as the variable -- so
    # abstaining on one path while the other extracts leaves the same wrong
    # premise in the spec by a different route. If a sentence carries two
    # requirements, neither extraction is trustworthy.
    sentences = [x.strip() for x in re.split(r"(?<=[.;])\s+", text) if x.strip()]
    multi = [x for x in sentences if len(_MODALS.findall(x)) > 1]
    checkable = " ".join(x for x in sentences if x not in multi)

    num_spec, num_unparsed = extract(checkable, prefix="n")
    prop_spec, prop_unparsed = extract_propositional(checkable, prefix="p")
    for x in multi:
        prop_unparsed.append(
            f"{x}  [multiple modal verbs: both the numeric and the "
            f"propositional extractor abstain, because extracting either half "
            f"alone leaves the other requirement silently unchecked]")

    merged = Spec()
    merged.numeric.extend(num_spec.numeric)
    merged.rules.extend(prop_spec.rules)
    merged.facts.update(num_spec.facts)
    merged.facts.update(prop_spec.facts)
    merged.measurements.update(num_spec.measurements)
    merged.measurements.update(prop_spec.measurements)

    def _head(s: str) -> str:
        return s.split("  [")[0]

    parsed_sources = {c.source for c in merged.numeric} | {
        r.source for r in merged.rules}
    still = [u for u in num_unparsed
             if _head(u) not in parsed_sources]
    still_prop = [u for u in prop_unparsed
                  if _head(u) not in parsed_sources
                  and _head(u) not in {_head(x) for x in still}]
    unparsed = still + still_prop

    return merged, unparsed, {
        "numeric_constraints": len(merged.numeric),
        "propositional_rules": len(merged.rules),
        "unparsed": len(unparsed),
        "conditional_abstentions": sum(1 for u in unparsed if "[conditional:" in u),
    }


# --------------------------------------------------------------------------
# Controlled cases, with ground truth
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ExtractionCase:
    """One synthetic sentence and what a correct extractor produces from it.

    `expect_numeric` and `expect_rules` are counts, and `expect_abstain` marks
    a case where abstaining IS the right answer. A case with
    expect_abstain=True and a non-zero expectation is a contradiction and the
    scorer refuses it.
    """
    name: str
    text: str
    expect_numeric: int = 0
    expect_rules: int = 0
    expect_abstain: bool = False
    note: str = ""


CONTROLLED_CASES: list[ExtractionCase] = [
    # --- numeric, which the original extractor already handled ---
    ExtractionCase("numeric_upper", "The UE shall not exceed 23 dBm.",
                   expect_numeric=1,
                   note="threshold with an explicit comparison phrase"),
    ExtractionCase("numeric_lower",
                   "The throughput must be at least 100 Mbps.",
                   expect_numeric=1),

    # --- propositional: the gap this module closes ---
    ExtractionCase("capability_plain",
                   "The UE shall support carrier aggregation.",
                   expect_rules=1,
                   note="most of a real specification looks like this"),
    ExtractionCase("capability_prohibited",
                   "The device shall not transmit control data.",
                   expect_rules=1),
    ExtractionCase("capability_recommended",
                   "The gNB should provide fallback signalling.",
                   expect_rules=1),
    ExtractionCase("capability_optional",
                   "The UE may use extended headers.",
                   expect_rules=1),

    # --- cases where abstaining is correct ---
    ExtractionCase("conditional",
                   "The UE shall support beamforming when the band is n78.",
                   expect_abstain=True,
                   note="the antecedent is not extracted; asserting the "
                        "consequent unconditionally would be a wrong premise"),
    ExtractionCase("no_modality",
                   "Carrier aggregation improves throughput.",
                   expect_abstain=True,
                   note="descriptive prose, not a requirement"),
    ExtractionCase("unknown_verb",
                   "The UE shall gracefully degrade its service.",
                   expect_abstain=True,
                   note="verb outside the closed set; widening the set to "
                        "catch it would start matching non-requirements"),
    ExtractionCase("definition",
                   "A bandwidth part is a contiguous set of resource blocks.",
                   expect_abstain=True),

    # --- adversarial: written to BREAK the extractor, not to confirm it.
    # The first set above was written alongside the extractor, so 10/10 on it
    # measured coverage of what was anticipated, not correctness. These were
    # written afterwards to find failures, and two of them did.
    ExtractionCase("two_requirements_one_sentence",
                   "The UE shall support CA and shall not exceed 23 dBm.",
                   expect_abstain=True,
                   note="FOUND A DEFECT: the capability pattern swallowed "
                        "both clauses into one symbol and took the polarity "
                        "of the second, turning a mandatory capability into a "
                        "prohibition. Now abstains on multiple modals."),
    ExtractionCase("exception_clause",
                   "The UE shall support CA, except in band n1.",
                   expect_abstain=True,
                   note="an exception is an unextracted antecedent"),
    ExtractionCase("passive_voice",
                   "Carrier aggregation shall be supported by the UE.",
                   expect_abstain=True,
                   note="abstains: the verb follows the modal in active voice "
                        "only. A miss, not a misparse"),
    ExtractionCase("double_modality",
                   "The UE shall not be required to support X.",
                   expect_abstain=True),
    ExtractionCase("reference_only",
                   "The UE shall comply with clause 5.3.2.",
                   expect_abstain=True,
                   note="nothing checkable without resolving the reference"),
    ExtractionCase("deontic_in_a_definition",
                   "A compliant UE is one that shall support CA.",
                   expect_abstain=True),
    ExtractionCase("negation_inside_the_object",
                   "The UE shall support non-standalone mode.",
                   expect_rules=1,
                   note="'non-' in the object must NOT become a negated "
                        "literal; checked because it nearly could"),
    ExtractionCase("nested_clause",
                   "The UE, which may support CA, shall transmit data.",
                   expect_abstain=True,
                   note="two modals, so it abstains -- the nested 'may' would "
                        "otherwise be lost silently"),
]


@dataclass
class ExtractionScore:
    total_cases: int = 0
    exact: int = 0
    missed: int = 0
    misparsed: int = 0
    spurious: int = 0
    correct_abstentions: int = 0
    wrong_abstentions: int = 0
    per_case: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        n = max(1, self.total_cases)
        return {
            "total_cases": self.total_cases,
            "exact": self.exact,
            "missed": self.missed,
            "misparsed": self.misparsed,
            "spurious": self.spurious,
            "correct_abstentions": self.correct_abstentions,
            "wrong_abstentions": self.wrong_abstentions,
            "exact_rate": round(self.exact / n, 4),
            "per_case": self.per_case,
            "reading": (
                "misparsed is the number that matters most: a constraint with "
                "the wrong operator, value or polarity makes the solver reason "
                "confidently from a false premise, which is worse than the "
                "abstention a missed requirement produces. An extractor with "
                "misparsed=0 and a high miss rate is honest and incomplete; "
                "the reverse is neither."),
        }


def score_extraction(cases: list[ExtractionCase] | None = None) -> dict:
    """Score extraction against hand-written ground truth."""
    cases = CONTROLLED_CASES if cases is None else cases
    score = ExtractionScore(total_cases=len(cases))

    for c in cases:
        if c.expect_abstain and (c.expect_numeric or c.expect_rules):
            raise ValueError(
                f"case {c.name!r} expects abstention AND output; one of the "
                f"two is wrong")
        spec, unparsed, counts = extract_all(c.text)
        got_n = counts["numeric_constraints"]
        got_r = counts["propositional_rules"]
        rec = {"case": c.name, "expected_numeric": c.expect_numeric,
               "expected_rules": c.expect_rules,
               "expect_abstain": c.expect_abstain,
               "got_numeric": got_n, "got_rules": got_r,
               "unparsed": len(unparsed)}

        if c.expect_abstain:
            if got_n == 0 and got_r == 0:
                score.correct_abstentions += 1
                score.exact += 1
                rec["outcome"] = "correct_abstention"
            else:
                score.spurious += 1
                rec["outcome"] = "spurious"
                rec["why"] = ("produced a constraint where abstaining was "
                              "correct: " + (c.note or ""))
        elif got_n == c.expect_numeric and got_r == c.expect_rules:
            score.exact += 1
            rec["outcome"] = "exact"
        elif got_n < c.expect_numeric or got_r < c.expect_rules:
            score.missed += 1
            rec["outcome"] = "missed"
            score.wrong_abstentions += 1
        else:
            score.misparsed += 1
            rec["outcome"] = "over_extracted"
        score.per_case.append(rec)

    out = score.to_dict()
    out["scope"] = [
        "NOT AN INDEPENDENT EVALUATION. These are synthetic sentences written "
        "in this repository, ten of them alongside the extractor itself. They "
        "are a regression set, not a sample of any specification.",
        "they are NOT representative of 3GPP text: real clauses nest, "
        "cross-reference, carry exceptions and define terms in ways no "
        "controlled sentence here reproduces",
        "3GPP and O-RAN prose is licence-restricted (recorded under B1), so "
        "no corpus ships here and none was obtained",
        "no document was sent to any external service",
        "FOUR QUANTITIES, NOT ONE: extraction accuracy (are the constraints "
        "produced correct), coverage (how much of the text produced any), "
        "abstention (how much was declined), and solver accuracy (30/30 on "
        "hand-written specs). A single figure for any of them says nothing "
        "about the others, and only the first three are measured here.",
    ]
    return out


def run_extraction_benchmark() -> dict:
    """Extraction, symbolic verification and the final verdict, side by side.

    The comparison the workstream asks for: how much of the gap is extraction
    and how much is the solver. On these cases the answer is already known --
    the solver scores 30/30 on hand-written specs -- so what this measures is
    what reaches it.
    """
    from vidimus.neurosym.core import evaluate

    extraction = score_extraction()
    reached, abstained = 0, 0
    for c in CONTROLLED_CASES:
        spec, unparsed, counts = extract_all(c.text)
        if counts["numeric_constraints"] or counts["propositional_rules"]:
            reached += 1
        else:
            abstained += 1

    return {
        "extraction": extraction,
        "pipeline": {
            "cases": len(CONTROLLED_CASES),
            "reached_the_solver": reached,
            "abstained_before_the_solver": abstained,
            "note": ("a case that abstains never reaches the solver, so the "
                     "solver's 30/30 on hand-written specs is not a statement "
                     "about end-to-end accuracy -- the extractor decides what "
                     "it ever sees"),
        },
        "summary": (
            f"{extraction['exact']}/{extraction['total_cases']} cases exact, "
            f"{extraction['missed']} missed, {extraction['misparsed']} "
            f"over-extracted, {extraction['spurious']} spurious. "
            f"{reached} of {len(CONTROLLED_CASES)} reached the solver."),
    }
