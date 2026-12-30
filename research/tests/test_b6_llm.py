"""The B6 model harness, offline: parsing, scoring and spending, with a fake model. No network."""

from __future__ import annotations

import json

from research.b6_llm import (
    EXTRACT_PROMPT,
    VERDICT_PROMPT,
    all_cases,
    parse_spec,
    parse_verdict,
    run,
)
from vidimus.neurosym.core import Verdict, evaluate


def _reply(text, cost=0.001):
    return {"id": "gen-x", "choices": [{"message": {"content": text}}], "usage": {"cost": cost}}


def test_the_prompts_carry_no_expected_answer_and_the_cases_are_73():
    cases = all_cases()
    assert len(cases) == 73
    for p in (VERDICT_PROMPT, EXTRACT_PROMPT):
        assert all(c.case_id not in p for c in cases)
        assert "UNKNOWN" in p and "SHOULD and MAY are never enforced" in p


def test_parse_verdict_takes_only_a_valid_verdict():
    assert parse_verdict('Sure: {"verdict": "non_conformant", "reason": "x"}') is Verdict.NON_CONFORMANT
    assert parse_verdict('{"verdict": "compliant"}') is None
    assert parse_verdict("conformant") is None


def test_a_correct_extraction_reaches_the_expected_verdict_through_the_solver():
    text = json.dumps({"rules": [{"if": [{"atom": "a"}], "then": {"atom": "b"}, "modality": "mandatory"},
                                 {"if": [{"atom": "b"}], "then": {"atom": "c"}, "modality": "mandatory"}],
                       "facts": {"a": True, "b": True, "c": False}})
    spec, why = parse_spec(text)
    assert why is None and evaluate(spec).verdict is Verdict.NON_CONFORMANT
    spec, _ = parse_spec(json.dumps({"rules": [{"if": [], "then": {"atom": "Latency"}, "modality": "mandatory"}],
                                     "facts": {"LATENCY": True}}))
    assert evaluate(spec).verdict is Verdict.CONFORMANT, "names are compared lower-cased"


def test_malformed_structure_is_refused_not_repaired():
    assert parse_spec("no json")[0] is None
    assert parse_spec('{"numeric": [{"variable": "x", "op": "=<", "value": 3}]}')[0] is None
    assert parse_spec('{"rules": [{"if": [], "then": {"atom": ""}}]}')[0] is None
    assert parse_spec('{"rules": [{"if": [], "then": {"atom": "x"}, "modality": "must"}]}')[0] is None


def test_unparsable_answers_score_indeterminate_and_spending_stops_at_the_cap():
    cases = all_cases()[:5]
    out = run(cases, ["m"], lambda m, s, u: _reply("I cannot tell", cost=0.004), max_usd=0.02)
    assert out["stopped"] and len(out["calls"]) == 5          # 5 calls x 0.004 reach 0.02
    r = out["results"]["m"]
    assert all(row["got"] == "indeterminate" for row in r["llm_only"]["rows"])
    assert r["unparsable"]["verdict"] == len(r["llm_only"]["rows"])


def test_an_always_conformant_model_shows_up_as_false_conformant():
    cases = all_cases()
    out = run(cases, ["m"], lambda m, s, u: _reply('{"verdict": "conformant"}' if "Answer with one JSON" in s else "{}"),
              max_usd=10)
    s = out["results"]["m"]["llm_only"]
    assert s["false_conformant"] == sum(c.expected is Verdict.NON_CONFORMANT for c in cases) == 16
    h = out["results"]["m"]["llm_plus_symbolic"]
    assert h["false_conformant"] <= s["false_conformant"]


def test_the_v2_extractor_refuses_what_it_marks_unrepresented():
    from research.b6_llm import EXTRACT_V2_PROMPT
    assert '"unrepresented"' in EXTRACT_V2_PROMPT
    cases = [c for c in all_cases() if c.case_id in ("amb-02", "sat-01")]
    vague = json.dumps({"rules": [], "measurements": {"latency": 40}, "unrepresented": ["Latency shall be reasonable"]})
    fine = json.dumps({"rules": [{"if": [], "then": {"atom": "encryption"}, "modality": "mandatory"}],
                       "facts": {"encryption": True}, "unrepresented": []})
    out = run(cases, ["m"], lambda m, s, u: _reply(vague if "reasonable" in u else fine), max_usd=10, roles=("extract_v2",))
    rows = {r["case_id"]: r for r in out["results"]["m"]["llm_plus_symbolic_v2"]["rows"]}
    assert rows["amb-02"]["got"] == "indeterminate" and "could not represent" in rows["amb-02"]["reason"]
    assert rows["sat-01"]["got"] == "conformant"
    assert out["results"]["m"]["unrepresented_cases"] == ["amb-02"]
    assert set(out["results"]["m"]) == {"llm_plus_symbolic_v2", "unparsable", "unrepresented_cases"}
