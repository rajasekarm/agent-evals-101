"""Is each run recorded where TRACING says, and nowhere else? Free: no model, no API key.

    pytest evals/test_tracing.py

The check that every step arrives needs the local MLflow (`docker compose up -d`), and
is skipped without it. It writes to an experiment of its own and deletes the trace.
"""

from typing import Any

import pytest
from langchain_openai import ChatOpenAI

import simulate
from customer_support_agent import agent, tracing, version
from customer_support_agent.agent import run_agent
from harness import fresh_store
from test_confirm import CANCEL, PENDING, PENDING_OWNER, Scripted

URI = "http://localhost:5001"


class Named(Scripted):
    model_name: str = "scripted-5.6"  # MLflow refuses a dot in a version's name


def ask() -> dict[str, Any]:
    model = Named(moves=[("get_order", {"order_id": PENDING}), CANCEL, "ok"])
    return run_agent("Cancel it", PENDING_OWNER, conn=fresh_store(), model=model)


@pytest.fixture(autouse=True)
def clean(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv("TRACING", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    tracing._connect_mlflow.cache_clear()
    tracing._version_id.cache_clear()
    yield
    tracing._connect_mlflow.cache_clear()
    tracing._version_id.cache_clear()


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


def test_a_version_says_what_it_is_made_of(monkeypatch: pytest.MonkeyPatch) -> None:
    tools, prompts = agent.make_tools(fresh_store(), PENDING_OWNER), {"system.md": "a", "planner.md": "b"}
    monkeypatch.setattr(version, "_committed", lambda name: {"system.md": "a", "planner.md": "b"}[name])
    monkeypatch.setattr(version, "_code", lambda: ("a1b2c3d" * 5, "main", ""))
    model = ChatOpenAI(model="some-model-5.6", reasoning_effort="none", api_key="sk-secret",  # pyright: ignore[reportArgumentType]
                       base_url="https://user:password@host.example/v1")
    name, params = version.describe("langchain", model, tools, prompts, 20)
    assert name == "langchain-some-model-5-6-a1b2c3d" and params["uncommitted_changes"] == "none"
    assert params["reasoning_effort"] == "none" and params["model_host"] == "host.example" and "add_up" in params["tools"]
    assert "sk-secret" not in str(params) and "password" not in str(params)
    changed, params = version.describe("langchain", model, tools, {**prompts, "system.md": "edited"}, 20)
    assert changed.startswith(name + "-changed-") and params["uncommitted_changes"] == "system.md"
    monkeypatch.setattr(version, "_code", lambda: ("a1b2c3d" * 5, "main", "123"))
    assert version.describe("dspy", model, tools, prompts, 20)[0].startswith("dspy-some-model-5-6-a1b2c3d-changed-")


@pytest.mark.parametrize("framework", ["langchain", "dspy"])
def test_every_step_reaches_mlflow(framework: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACING", "mlflow")
    monkeypatch.setenv("AGENT_FRAMEWORK", framework)
    monkeypatch.setattr(tracing, "EXPERIMENT", "tracing-tests")
    monkeypatch.setattr(tracing.warnings, "warn", lambda *_, **__: None)
    if not tracing._mlflow_ready():
        pytest.skip(f"MLflow is not running at {URI}")
    import mlflow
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
        [made_by] = [m for m in mlflow.search_logged_models(output_format="list")
                     if m.model_id == trace.info.trace_metadata["mlflow.modelId"]]
        assert made_by.name.startswith(f"{framework}-scripted-") and made_by.params["framework"] == framework
        before = len(mlflow.search_logged_models(output_format="list"))
        tracing._version_id.cache_clear()
        assert tracing._version_id(made_by.name, tuple(made_by.params.items())) == made_by.model_id, "reused, not made again"
        other = tracing._version_id(made_by.name, (*made_by.params.items(), ("extra", "1")))
        assert other != made_by.model_id and len(mlflow.search_logged_models(output_format="list")) == before + 1
        [feedback] = [a for a in trace.info.assessments if a.name == "code_checks_passed"]
        assert feedback.value is False and feedback.rationale == "wrong action"
    finally:
        client.delete_traces(trace.info.experiment_id, trace_ids=[span.trace_id])
        for m in mlflow.search_logged_models(output_format="list"):
            mlflow.MlflowClient().delete_logged_model(m.model_id)


def test_simulated_conversations_are_linked_to_a_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """The simulator starts the workflow itself, not through run_agent."""
    monkeypatch.setenv("TRACING", "mlflow")
    monkeypatch.setattr(tracing, "EXPERIMENT", "tracing-tests")
    monkeypatch.setattr(tracing.warnings, "warn", lambda *_, **__: None)
    if not tracing._mlflow_ready():
        pytest.skip(f"MLflow is not running at {URI}")
    import mlflow
    from mlflow.tracing.client import TracingClient

    monkeypatch.setattr(simulate, "default_model", lambda: Named(moves=["ok", "ok"]))
    case = simulate.Case("x", "s", "b", PENDING_OWNER, "goal", [], "why", PENDING, "item")

    def customer(_case: simulate.Case, messages: list[Any]) -> str:
        return simulate.END if len(messages) > 3 else "Hello"

    def run(record: bool) -> set[str]:
        assert not simulate.run_case(case, judged=False, record=record, customer=customer, check=lambda *_: []).error
        tracing.flush()
        return {t.info.trace_id for t in client.search_traces(experiment_ids=[experiment])}

    client, experiment = TracingClient(), mlflow.set_experiment("tracing-tests").experiment_id
    traces = run(record=True)
    try:
        [trace_id] = traces
        [made_by] = mlflow.search_logged_models(output_format="list")
        assert client.get_trace_info(trace_id).trace_metadata["mlflow.modelId"] == made_by.model_id
        assert run(record=False) == traces, "the hidden exam is not recorded"
    finally:
        client.delete_traces(experiment, trace_ids=list(traces))
        for m in mlflow.search_logged_models(output_format="list"):
            mlflow.MlflowClient().delete_logged_model(m.model_id)
