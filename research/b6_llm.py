"""B6 with a real language model: the model alone against the model as extractor with the solver deciding (protocol P10).

    python -m research.b6_llm --plan                                   # no call: cases, arms, models
    python -m research.b6_llm --out <file.json> [--max-usd 1.0]        # PAID: needs OPENROUTER_API_KEY in the environment

Two arms per model, on the 73 hand-written cases (the original 30 and the extended 43):

    llm_only           the model reads the prose and the verdict definitions and answers a verdict
    llm_plus_symbolic  the model turns the prose into a Spec (rules, numeric bounds, facts, measurements);
                       `vidimus.neurosym.evaluate` decides. Unparsable output is scored as what it is: no Spec, so INDETERMINATE.

Both arms see the same definitions of the three verdicts, written from the module's semantics. Neither sees the expected verdict,
the category or the hand-written structure. The key is read from the environment, sent to OpenRouter only, and never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vidimus.neurosym.benchmark import Case, build_benchmark, score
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

MODELS = {"anthropic/claude-sonnet-4.6": None, "google/gemini-3.8-flash": "google-vertex"}
API = "https://openrouter.ai/api/v1"

SEMANTICS = """You judge whether a system conforms to a short requirement text. The text states requirements and then what is
known about the system. Use exactly these definitions:
- Only SHALL and SHALL NOT requirements (mandatory, prohibited) count. SHOULD and MAY are never enforced.
- A fact that the text does not state is UNKNOWN, not false.
- conformant: every mandatory requirement holds in EVERY situation consistent with what is stated.
- non_conformant: some mandatory requirement fails in EVERY situation consistent with what is stated.
- indeterminate: the requirements contradict each other (nothing could comply), or what is stated leaves a mandatory
  requirement undecided, or the text is too vague to decide."""

VERDICT_PROMPT = SEMANTICS + """

Answer with one JSON object and nothing else: {"verdict": "conformant" | "non_conformant" | "indeterminate", "reason": "<one sentence>"}"""

EXTRACT_PROMPT = SEMANTICS + """

Do NOT decide the verdict. Translate the text into this JSON structure, and output only the JSON object:
{"rules": [{"if": [{"atom": "<name>", "negated": false}], "then": {"atom": "<name>", "negated": false},
            "modality": "mandatory" | "prohibited" | "recommended" | "optional"}],
 "numeric": [{"variable": "<name>", "op": "<=" | "<" | ">=" | ">" | "==" | "!=", "value": <number>,
              "modality": "mandatory" | "prohibited" | "recommended" | "optional"}],
 "facts": {"<atom>": true | false},
 "measurements": {"<variable>": <number>}}
Rules: "X shall hold" with no condition has "if": []. "X shall not hold" is modality "prohibited" with "then" X (not negated).
For numbers, "op" states what is PERMITTED: "shall not exceed 50" is {"op": "<=", "value": 50, "modality": "prohibited"}.
Use one short lower-case name per atom or variable, the same name every time it occurs. Put in "facts" only what the text states;
leave unknown facts out. Convert units so that a bound and its measurement use the same unit."""

# Follow-up (31 Dec, second pre-registration): the same prompt plus a way to say "I could not represent this". The first run
# showed vague requirements silently dropped and facts invented, which the solver then judged conformant.
EXTRACT_V2_PROMPT = EXTRACT_PROMPT.replace(
    ' "measurements": {"<variable>": <number>}}',
    ' "measurements": {"<variable>": <number>},\n "unrepresented": ["<each sentence or requirement you could not represent exactly>"]}',
) + """
If a requirement is vague (no checkable condition or number), or if deciding it would need a fact the text does not state, do NOT
invent an atom or a fact for it: copy it into "unrepresented". Leave "unrepresented" empty only if everything was represented."""


def _json_object(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return v if isinstance(v, dict) else None


def parse_verdict(text: str) -> Verdict | None:
    v = _json_object(text)
    try:
        return Verdict(str(v["verdict"]).strip().lower()) if v else None
    except (KeyError, ValueError):
        return None


def _lit(d: Any) -> Literal:
    if not isinstance(d, dict) or not str(d.get("atom", "")).strip():
        raise ValueError(f"not an atom: {d!r}")
    return Literal(str(d["atom"]).strip().lower(), bool(d.get("negated", False)))


def unrepresented(text: str) -> list[str]:
    v = _json_object(text) or {}
    u = v.get("unrepresented") or []
    return [str(x) for x in u] if isinstance(u, list) else [str(u)]


def parse_spec(text: str) -> tuple[Spec | None, str | None]:
    """The model's structure as a Spec, or None with the reason. Nothing is guessed or repaired beyond lower-casing names."""
    v = _json_object(text)
    if v is None:
        return None, "no JSON object"
    try:
        rules = [Rule(f"m{i}", tuple(_lit(a) for a in r.get("if", [])), _lit(r["then"]), Modality(r.get("modality", "mandatory")))
                 for i, r in enumerate(v.get("rules", []))]
        numeric = [NumericConstraint(f"n{i}", str(n["variable"]).strip().lower(), str(n["op"]), float(n["value"]),
                                     Modality(n.get("modality", "mandatory")))
                   for i, n in enumerate(v.get("numeric", []))]
        for n in numeric:
            if n.op not in NumericConstraint._OPS:
                raise ValueError(f"unknown operator {n.op!r}")
        facts = {str(k).strip().lower(): bool(b) for k, b in (v.get("facts") or {}).items() if isinstance(b, bool)}
        meas = {str(k).strip().lower(): float(x) for k, x in (v.get("measurements") or {}).items()}
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        return None, f"malformed: {e}"
    return Spec(rules=rules, numeric=numeric, facts=facts, measurements=meas), None


@dataclass
class Call:
    model: str
    role: str
    case_id: str
    text: str = ""
    generation_id: str | None = None
    cost: float | None = None
    error: str | None = None
    usage: dict = field(default_factory=dict)


def openrouter(model: str, system: str, user: str, *, max_tokens: int = 1024, timeout: int = 120) -> dict:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set; nothing was called")
    body: dict[str, Any] = {"model": model, "temperature": 0, "max_tokens": max_tokens, "usage": {"include": True},
                            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if MODELS.get(model):
        body["provider"] = {"order": [MODELS[model]], "allow_fallbacks": False}
    req = urllib.request.Request(f"{API}/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def key_usage() -> float | None:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    try:
        req = urllib.request.Request(f"{API}/key", headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return float(json.loads(r.read())["data"]["usage"])
    except (urllib.error.URLError, KeyError, ValueError, TypeError):
        return None


class Recorded:
    """A reasoner over the calls already made, so `score` can be reused unchanged and nothing is called twice."""

    is_stub = False

    def __init__(self, name: str, decide: Callable[[Case], Reasoning]):
        self.name = name
        self._decide = decide

    def __call__(self, case: Case) -> Reasoning:
        return self._decide(case)


PROMPTS = {"verdict": VERDICT_PROMPT, "extract": EXTRACT_PROMPT, "extract_v2": EXTRACT_V2_PROMPT}
ARM_OF = {"verdict": "llm_only", "extract": "llm_plus_symbolic", "extract_v2": "llm_plus_symbolic_v2"}


def run(cases: list[Case], models: list[str], ask: Callable[[str, str, str], dict], max_usd: float,
        roles: tuple[str, ...] = ("verdict", "extract")) -> dict:
    calls: list[Call] = []
    spent = 0.0
    stopped = None
    answers: dict[tuple[str, str, str], Call] = {}
    for model in models:
        for c in cases:
            for role in roles:
                system = PROMPTS[role]
                if spent >= max_usd:
                    stopped = f"cost {spent:.4f} USD reached the {max_usd} USD stop"
                    break
                call = Call(model, role, c.case_id)
                try:
                    r = ask(model, system, c.prose)
                    call.text = r["choices"][0]["message"]["content"] or ""
                    call.generation_id = r.get("id")
                    call.usage = r.get("usage") or {}
                    call.cost = call.usage.get("cost")
                except Exception as e:
                    call.error = str(e)[:300]
                spent += call.cost or 0.0
                calls.append(call)
                answers[(model, role, c.case_id)] = call
    results: dict[str, Any] = {}
    for model in models:
        def only(case: Case, m: str = model) -> Reasoning:
            call = answers.get((m, "verdict", case.case_id))
            v = parse_verdict(call.text) if call and not call.error else None
            return Reasoning(v or Verdict.INDETERMINATE, "model verdict" if v else "no parsable verdict: scored indeterminate")

        def hybrid(case: Case, m: str = model, role: str = "extract") -> Reasoning:
            call = answers.get((m, role, case.case_id))
            spec, why = parse_spec(call.text) if call and not call.error else (None, "no answer")
            if spec is None:
                return Reasoning(Verdict.INDETERMINATE, f"no usable structure ({why}): scored indeterminate")
            if role == "extract_v2" and unrepresented(call.text):
                return Reasoning(Verdict.INDETERMINATE, "the extractor could not represent: " + "; ".join(unrepresented(call.text)))
            return evaluate(spec)

        ran = [c for c in cases if all((model, r, c.case_id) in answers for r in roles)]
        res: dict[str, Any] = {}
        for role in roles:
            decide = only if role == "verdict" else (lambda case, m=model, r=role: hybrid(case, m, r))
            res[ARM_OF[role]] = score(Recorded(ARM_OF[role], decide), ran)
        res["unparsable"] = {role: sum((parse_verdict if role == "verdict" else (lambda t: parse_spec(t)[0]))(
            answers[(model, role, c.case_id)].text) is None for c in ran) for role in roles}
        if "extract_v2" in roles:
            res["unrepresented_cases"] = [c.case_id for c in ran if unrepresented(answers[(model, "extract_v2", c.case_id)].text)]
        results[model] = res
    return {"results": results, "spent_usage_cost_usd": round(spent, 6), "stopped": stopped,
            "calls": [c.__dict__ for c in calls]}


def all_cases() -> list[Case]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tests.test_neurosym_cases import extended_cases
    return build_benchmark() + extended_cases()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-usd", type=float, default=1.0)
    ap.add_argument("--cases", help="comma-separated case ids (the pre-registered pilot); default: all 73")
    ap.add_argument("--models", default=",".join(MODELS), help="comma-separated, from MODELS")
    ap.add_argument("--roles", default="verdict,extract", help="comma-separated: verdict, extract, extract_v2")
    ap.add_argument("--max-tokens", type=int, default=1024)
    a = ap.parse_args()
    cases = all_cases()
    if a.cases:
        want = a.cases.split(",")
        cases = [c for c in cases if c.case_id in want]
        if len(cases) != len(want):
            ap.error("unknown case id")
    models = a.models.split(",")
    roles = tuple(a.roles.split(","))
    if any(m not in MODELS for m in models) or any(r not in PROMPTS for r in roles):
        ap.error("unknown model or role")
    if a.plan:
        print(json.dumps({"cases": len(cases), "models": models, "arms": [ARM_OF[r] for r in roles],
                          "max_tokens": a.max_tokens, "calls": len(cases) * len(roles) * len(models)}, indent=2))
        return 0
    if not a.out:
        ap.error("--out is required")
    before = key_usage()
    t0 = time.time()
    out = run(cases, models, lambda m, s, u: openrouter(m, s, u, max_tokens=a.max_tokens), a.max_usd, roles)
    time.sleep(3)
    after = key_usage()
    out["meta"] = {"protocol": "P10 live", "cases": len(cases), "models": {m: MODELS[m] for m in models}, "roles": list(roles),
                   "temperature": 0, "max_tokens": a.max_tokens,
                   "seconds": round(time.time() - t0, 1), "key_usage_before": before, "key_usage_after": after,
                   "key_usage_delta": None if before is None or after is None else round(after - before, 6)}
    a.out.write_text(json.dumps(out, indent=2))
    for m, r in out["results"].items():
        for arm in (ARM_OF[x] for x in roles):
            s = r[arm]
            print(f"{m} {arm}: accuracy {s['accuracy']}, false conformant {s['false_conformant']}/{sum(c.expected is Verdict.NON_CONFORMANT for c in cases)}, "
                  f"correct refusal {s['correct_refusal_rate']}, over-refusal {s['over_refusal']}")
    print(json.dumps({k: out["meta"][k] for k in ("key_usage_delta", "seconds")}), "usage cost", out["spent_usage_cost_usd"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
