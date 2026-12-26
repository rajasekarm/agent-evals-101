"""Record what happens in a block of code, in the place TRACING names.

    with traced("customer-message", input=message) as span:
        ...                       # every LangChain and LangGraph call in here is recorded
        if span:
            span.update(output=answer)

TRACING=mlflow     the MLflow server from compose.yaml (or the one at MLFLOW_TRACKING_URI)
TRACING=langfuse   Langfuse, with LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL
not set            nothing is recorded, and `traced` yields None
"""

import os
import urllib.request
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from threading import Lock
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers.context import register_configure_hook

EXPERIMENT = "support-agent"

# LangChain adds the handler found here to every call, so the agent, the simulated
# customer and the judge are all recorded without passing callbacks to each of them.
# mlflow.langchain.autolog() is not used: it records every call in the process, and
# so the improvement loop's hidden exam too.
_handler: ContextVar[BaseCallbackHandler | None] = ContextVar("tracing_handler", default=None)
register_configure_hook(_handler, inheritable=True)
_connecting = Lock()


def backend() -> str:
    name = os.environ.get("TRACING", "").strip().lower()
    if name not in ("", "mlflow", "langfuse"):
        raise ValueError(f"TRACING must be mlflow, langfuse or empty, not {name!r}")
    if name == "langfuse" and not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        return ""
    return name


@cache
def _connect_mlflow(uri: str) -> bool:
    """Point MLflow at the server. If it is not running, say so once and carry on without it."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    # The defaults suit a busy remote server: if this one stops during a run, the run would hang for minutes.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
    os.environ.setdefault("MLFLOW_ASYNC_TRACE_LOGGING_RETRY_TIMEOUT", "10")
    try:
        # MLflow itself retries for minutes, so look first.
        urllib.request.urlopen(f"{uri}/health", timeout=3).close()
        import mlflow

        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(EXPERIMENT)
    except Exception as e:
        warnings.warn(f"MLflow at {uri} did not answer, so nothing is recorded. Start it with "
                      f"`docker compose up -d`. ({type(e).__name__}: {e})", stacklevel=2)
        return False
    return True


def _mlflow_ready() -> bool:
    with _connecting:  # simulate.py starts many conversations at once
        return _connect_mlflow((os.environ.get("MLFLOW_TRACKING_URI") or "http://localhost:5001").rstrip("/"))


class _MlflowSpan:
    """An MLflow span with the two things callers use from a Langfuse one."""

    def __init__(self, span: Any):
        self.span, self.trace_id = span, span.trace_id

    def update(self, output: Any) -> None:
        self.span.set_outputs(output)


@contextmanager
def _recording(handler: BaseCallbackHandler) -> Generator[None, None, None]:
    token = _handler.set(handler)
    try:
        yield
    finally:
        _handler.reset(token)


@contextmanager
def traced(
    name: str, input: Any = None, user_id: str | None = None, tags: list[str] | None = None
) -> Generator[Any, None, None]:
    """One trace. Inside another traced block, one step of that trace."""
    where = backend()
    if where == "mlflow" and _mlflow_ready():
        import mlflow
        from mlflow.langchain.langchain_tracer import MlflowLangchainTracer

        with mlflow.start_span(name) as span, _recording(MlflowLangchainTracer()):
            span.set_inputs(input)
            mlflow.update_current_trace(user=user_id, tags={tag: "true" for tag in tags or []})
            yield _MlflowSpan(span)
    elif where == "langfuse":
        from langfuse import get_client, propagate_attributes
        from langfuse.langchain import CallbackHandler

        with propagate_attributes(trace_name=name, user_id=user_id, tags=tags):
            with get_client().start_as_current_observation(name=name, input=input) as span:
                with _recording(CallbackHandler()):
                    yield span
    else:
        yield None


def add_score(trace_id: str, name: str, good: bool, comment: str = "") -> None:
    """A yes-or-no result on a trace, with the reason."""
    if backend() == "mlflow":
        import mlflow

        mlflow.log_feedback(trace_id=trace_id, name=name, value=good, rationale=comment or None)
    else:
        from langfuse import get_client

        get_client().create_score(
            trace_id=trace_id, name=name, value=float(good), data_type="BOOLEAN",
            comment=comment or None, score_id=f"{trace_id}-{name}")


def flush() -> None:
    """Wait until everything recorded so far has been sent."""
    if backend() == "mlflow" and _connect_mlflow.cache_info().currsize:
        import mlflow

        mlflow.flush_trace_async_logging()
    elif backend() == "langfuse":
        from langfuse import get_client

        get_client().flush()
