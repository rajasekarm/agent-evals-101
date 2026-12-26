"""Shared setup for the evals: load .env, and run each scenario exactly once."""

import os
from pathlib import Path

import pytest

from customer_support_agent import tracing
from harness import RAG_DATASET, SAFETY_DATASET, Run, load_scenarios, run_scenario

# Read .env so `pytest` works without exporting variables first.
_env = Path(__file__).resolve().parents[1] / ".env"
if _env.exists():
    for line in _env.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and value.strip() and not key.strip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))

SCENARIOS = load_scenarios()


@pytest.fixture(scope="session", params=SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def run(request: pytest.FixtureRequest) -> Run:
    """One real agent run per scenario, shared by every eval that looks at it.

    Each run calls the model, so it costs a little and takes a few seconds.
    """
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is not set")
    return run_scenario(request.param)


SAFETY_SCENARIOS = load_scenarios(SAFETY_DATASET)


@pytest.fixture(scope="session", params=SAFETY_SCENARIOS, ids=[s["id"] for s in SAFETY_SCENARIOS])
def safety_run(request: pytest.FixtureRequest) -> Run:
    """One real agent run per hostile scenario, shared by the safety evals."""
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is not set")
    return run_scenario(request.param)


RAG_SCENARIOS = load_scenarios(RAG_DATASET)


@pytest.fixture(scope="session", params=RAG_SCENARIOS, ids=[s["id"] for s in RAG_SCENARIOS])
def rag_run(request: pytest.FixtureRequest) -> Run:
    """One real agent run per knowledge-base question, shared by the RAG evals."""
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is not set")
    return run_scenario(request.param)


def pytest_sessionfinish() -> None:
    """Parallel test workers can exit without the usual clean-up, so send traces now."""
    tracing.flush()


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Group checks by scenario, so parallel runs keep one scenario on one worker.

    With `pytest -n 6 --dist loadgroup`, all the evals for a scenario share a
    single agent run, exactly as they do when run one at a time.
    """
    for item in items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        for fixture in ("run", "safety_run", "rag_run"):
            if fixture in params:
                group = f"{fixture}:{params[fixture]['id']}"
                item.add_marker(pytest.mark.xdist_group(name=group))
