"""Is each run recorded where TRACING says, and nowhere else? Free: no model, no API key.

    pytest evals/test_tracing.py

The check that every step arrives needs the local MLflow (`docker compose up -d`), and
is skipped without it. It writes to an experiment of its own and deletes the trace.
"""

from typing import Any

import pytest

from customer_support_agent import tracing
from customer_support_agent.agent import run_agent
from harness import fresh_store
from test_confirm import CANCEL, PENDING, PENDING_OWNER, Scripted

URI = "http://localhost:5001"


def ask() -> dict[str, Any]:
    model = Scripted(moves=[("get_order", {"order_id": PENDING}), CANCEL, "ok"])
    return run_agent("Cancel it", PENDING_OWNER, conn=fresh_store(), model=model)


@pytest.fixture(autouse=True)
def clean(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv("TRACING", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    tracing._connect_mlflow.cache_clear()
    yield
    tracing._connect_mlflow.cache_clear()


def test_langfuse_keys_alone_send_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    with tracing.traced("x") as span:
        assert span is None and tracing._handler.get() is None


def test_a_typo_in_tracing_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACING", "mlfow")
    with pytest.raises(ValueError, match="mlfow"):
        tracing.backend()


def test_the_agent_still_answers_when_mlflow_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACING", "mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")
    with pytest.warns(UserWarning, match="docker compose up"):
        assert ask()["messages"][-1].text


@pytest.mark.parametrize("framework", ["langchain", "dspy"])
def test_every_step_reaches_mlflow(framework: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACING", "mlflow")
    monkeypatch.setenv("AGENT_FRAMEWORK", framework)
    monkeypatch.setattr(tracing, "EXPERIMENT", "tracing-tests")
    monkeypatch.setattr(tracing.warnings, "warn", lambda *_, **__: None)
    if not tracing._mlflow_ready():
        pytest.skip(f"MLflow is not running at {URI}")
    from mlflow.tracing.client import TracingClient

    with tracing.traced("simulated-conversation", "in", "someone", ["simulated"]) as span:
        ask()
        span.update(output="out")
        tracing.add_score(span.trace_id, "code_checks_passed", False, "wrong action")
    ask_outside = tracing._handler.get()
    tracing.flush()
    client = TracingClient()
    trace = client.get_trace(span.trace_id)
    try:
        assert ask_outside is None, "nothing outside a traced block is recorded, such as the hidden exam"
        names = [s.name for s in trace.data.spans]
        assert {"simulated-conversation", "customer-message", "planner", "get_order", "cancel_order"} <= set(names)
        assert sum(s.span_type == "CHAT_MODEL" for s in trace.data.spans) == 4, "the plan and three moves"
        assert sum(s.parent_id is None for s in trace.data.spans) == 1, "one trace, not several"
        assert trace.info.tags["simulated"] == "true"
        [feedback] = [a for a in trace.info.assessments if a.name == "code_checks_passed"]
        assert feedback.value is False and feedback.rationale == "wrong action"
    finally:
        client.delete_traces(trace.info.experiment_id, trace_ids=[span.trace_id])
