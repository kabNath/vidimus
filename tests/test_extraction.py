"""Constraint extraction: what reaches the solver, and what must not.

The solver scores 30/30 on hand-written specs. Extraction decides what it ever
sees, so these tests are about the extractor abstaining rather than guessing:
a missed requirement produces an INDETERMINATE verdict, a misparsed one makes
the solver reason confidently from a false premise.
"""

import pytest

from vidimus.neurosym.extraction import (CONTROLLED_CASES, ExtractionCase,
                                         extract_all, extract_propositional,
                                         run_extraction_benchmark,
                                         score_extraction)


def test_the_numeric_extractor_alone_drops_capability_requirements():
    """The gap this module closes: core.extract emits only NumericConstraint,
    so 'shall support X' -- most of a real specification -- was unparsed."""
    from vidimus.neurosym.core import extract
    spec, unparsed = extract("The UE shall support carrier aggregation.")
    assert spec.numeric == [] and len(unparsed) == 1


def test_propositional_extraction_handles_the_four_modalities():
    for text, modality, negated in [
        ("The UE shall support carrier aggregation.", "mandatory", False),
        ("The device shall not transmit control data.", "prohibited", True),
        ("The gNB should provide fallback signalling.", "recommended", False),
        ("The UE may use extended headers.", "optional", False),
    ]:
        spec, _ = extract_propositional(text)
        assert len(spec.rules) == 1, text
        assert spec.rules[0].modality.value == modality
        assert spec.rules[0].consequent.negated is negated


def test_a_sentence_with_two_modals_abstains_on_BOTH_paths():
    """THE DEFECT THE ADVERSARIAL CASES FOUND. 'shall support CA and shall not
    exceed 23 dBm' was swallowed into one symbol carrying the polarity of the
    SECOND clause, so a mandatory capability came out prohibited. Abstaining
    on only the propositional path left core.extract pulling '23 dBm' out with
    'the ue' as the variable -- the same wrong premise by another route."""
    text = "The UE shall support CA and shall not exceed 23 dBm."
    spec, unparsed, counts = extract_all(text)
    assert counts["numeric_constraints"] == 0
    assert counts["propositional_rules"] == 0
    assert any("multiple modal verbs" in u for u in unparsed)


def test_a_conditional_abstains_rather_than_asserting_its_consequent():
    spec, unparsed = extract_propositional(
        "The UE shall support beamforming when the band is n78.")
    assert spec.rules == []
    assert any("conditional" in u for u in unparsed)


def test_negation_inside_the_object_is_not_a_negated_literal():
    """'non-standalone mode' is a capability name, not a prohibition."""
    spec, _ = extract_propositional("The UE shall support non-standalone mode.")
    assert len(spec.rules) == 1
    assert spec.rules[0].consequent.negated is False
    assert "non_standalone" in spec.rules[0].consequent.name


def test_a_verb_outside_the_closed_set_abstains():
    """Widening the verb set raises recall and starts matching sentences that
    are not requirements, which is the misparse class."""
    spec, unparsed = extract_propositional(
        "The UE shall gracefully degrade its service.")
    assert spec.rules == [] and unparsed


def test_prose_without_a_modality_abstains():
    spec, unparsed = extract_propositional(
        "Carrier aggregation improves throughput.")
    assert spec.rules == [] and unparsed


def test_two_phrasings_of_one_capability_share_a_symbol():
    """Different symbols for the same capability make the solver see two
    unrelated propositions."""
    a, _ = extract_propositional("The UE shall support Carrier Aggregation.")
    b, _ = extract_propositional("The UE shall support carrier aggregation.")
    assert a.rules[0].consequent.name == b.rules[0].consequent.name


def test_different_capabilities_do_not_collide():
    a, _ = extract_propositional("The UE shall support carrier aggregation.")
    b, _ = extract_propositional("The UE shall support beamforming.")
    assert a.rules[0].consequent.name != b.rules[0].consequent.name


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def test_the_scorer_separates_missed_from_misparsed():
    out = score_extraction()
    assert set(out) >= {"missed", "misparsed", "spurious",
                        "correct_abstentions"}
    assert "worse than the abstention" in out["reading"]


def test_a_contradictory_case_is_refused():
    with pytest.raises(ValueError, match="abstention AND output"):
        score_extraction([ExtractionCase("bad", "x", expect_rules=1,
                                         expect_abstain=True)])


def test_the_controlled_set_includes_cases_written_to_break_it():
    """The first ten cases were written alongside the extractor, so passing
    them measured coverage of what was anticipated. These came afterwards."""
    names = {c.name for c in CONTROLLED_CASES}
    assert "two_requirements_one_sentence" in names
    assert "passive_voice" in names
    assert "nested_clause" in names
    adversarial = next(c for c in CONTROLLED_CASES
                       if c.name == "two_requirements_one_sentence")
    assert "FOUND A DEFECT" in adversarial.note


def test_the_benchmark_reports_what_never_reached_the_solver():
    out = run_extraction_benchmark()
    p = out["pipeline"]
    assert p["reached_the_solver"] + p["abstained_before_the_solver"] == p["cases"]
    assert "the extractor decides what it ever sees" in p["note"]


def test_the_scope_refuses_to_be_read_as_an_independent_evaluation():
    """Ten of the cases were written alongside the extractor. The set is a
    regression suite, not a sample of any specification."""
    out = score_extraction()
    joined = " ".join(out["scope"])
    assert "NOT AN INDEPENDENT EVALUATION" in joined
    assert "NOT representative of 3GPP" in joined
    assert "licence-restricted" in joined
    assert "no document was sent" in joined.lower()


def test_the_scope_keeps_the_four_quantities_apart():
    """Extraction accuracy, coverage, abstention and solver accuracy are
    different numbers, and a single figure for one says nothing about the
    others."""
    joined = " ".join(score_extraction()["scope"])
    assert "FOUR QUANTITIES" in joined
    for q in ("extraction accuracy", "coverage", "abstention",
              "solver accuracy"):
        assert q in joined
