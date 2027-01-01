"""What @vidimus.audit and vidimus.trace() record: inputs, outputs, status, truncation.

These traces become Merkle leaves, so what they capture (and what they cut) is part of what an
attestation commits to.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import vidimus
from vidimus.audit.schemas import Trace
from vidimus.config import get_config, reset_config

WS = "deco-ws"


@pytest.fixture(autouse=True)
def fresh_config(tmp_path: Path) -> None:
    reset_config()
    vidimus.init(workspace=WS, home_dir=tmp_path)


def _only_trace() -> Trace:
    traces = get_config().store.list_traces(workspace=WS)
    assert len(traces) == 1
    return traces[0]


class TestAuditDecorator:
    def test_records_arguments_return_value_and_ok_status(self) -> None:
        @vidimus.audit
        def agent(q: str, *, k: int = 1) -> str:
            return f"answer to {q}"

        assert agent("why", k=3) == "answer to why"
        t = _only_trace()
        assert t.workspace == WS
        assert t.input == "'why', k=3"
        assert t.output == "answer to why"
        (span,) = t.spans
        assert span.status == "ok"
        assert span.name.endswith("agent")
        assert span.end_ns >= span.start_ns

    def test_custom_name_and_preserved_metadata(self) -> None:
        @vidimus.audit(name="support_agent")
        def handle(q: str) -> str:
            """Docstring kept."""
            return q

        handle("x")
        assert _only_trace().spans[0].name == "support_agent"
        assert handle.__name__ == "handle"
        assert handle.__doc__ == "Docstring kept."

    def test_exception_propagates_and_is_recorded_as_error(self) -> None:
        @vidimus.audit
        def failing(q: str) -> str:
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            failing("q")
        t = _only_trace()
        assert t.spans[0].status == "error"
        assert t.output == "None"

    def test_dict_output_is_kept_structured(self) -> None:
        @vidimus.audit
        def agent() -> dict[str, object]:
            return {"answer": 42, "sources": ["a"]}

        agent()
        assert _only_trace().output == {"answer": 42, "sources": ["a"]}

    def test_long_values_are_truncated_and_long_strings_are_marked(self) -> None:
        @vidimus.audit
        def agent(q: str) -> str:
            return "y" * 5000

        agent("x" * 5000)
        t = _only_trace()
        assert isinstance(t.input, str) and len(t.input) == 2000
        assert t.output == "y" * 2000 + "...[truncated]"

    def test_long_non_string_output_is_truncated_without_marker(self) -> None:
        @vidimus.audit
        def agent() -> list[int]:
            return list(range(5000))

        agent()
        out = _only_trace().output
        assert isinstance(out, str) and len(out) == 2000 and out.startswith("[0, 1, 2")


class TestTraceContextManager:
    def test_records_input_output_and_metadata(self) -> None:
        with vidimus.trace("manual_op") as t:
            t.set_input("question")
            t.set_output({"a": 1})
            t.set_metadata(model="m1")
            t.set_metadata(cost_usd=0.01)
        rec = _only_trace()
        assert rec.input == "question"
        assert rec.output == {"a": 1}
        assert rec.metadata == {"model": "m1", "cost_usd": 0.01}
        assert rec.spans[0].name == "manual_op"
        assert rec.spans[0].status == "ok"

    def test_exception_is_reraised_and_trace_still_stored_as_error(self) -> None:
        with pytest.raises(ValueError, match="bad"), vidimus.trace("failing_op") as t:
            t.set_input("q")
            raise ValueError("bad")
        rec = _only_trace()
        assert rec.spans[0].status == "error"
        assert rec.input == "q"
        assert rec.output == ""

    def test_non_string_values_are_stored_as_repr(self) -> None:
        with vidimus.trace("op") as t:
            t.set_input(("a", 1))
            t.set_output(3.5)
        rec = _only_trace()
        assert rec.input == "('a', 1)"
        assert rec.output == "3.5"
