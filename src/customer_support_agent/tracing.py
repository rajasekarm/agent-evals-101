"""Record what happens in a block of code, in the place TRACING names.

    with traced("customer-message", input=message) as span:
        ...                       # every LangChain and LangGraph call in here is recorded
        if span:
            span.update(output=answer)

TRACING=mlflow     the MLflow server from compose.yaml (or the one at MLFLOW_TRACKING_URI)
TRACING=langfuse   Langfuse, with LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL
not set            nothing is recorded, and `traced` yields None
"""

import fcntl
import logging
import os
import tempfile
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

        # It warns that a new version has no input schema, which only matters for a model MLflow would serve.
        logging.getLogger("mlflow.models.signature").setLevel(logging.ERROR)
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


def recording() -> bool:
    """Is this code inside a `traced` block that is being recorded?"""
    return _handler.get() is not None


@contextmanager
def _recording(handler: BaseCallbackHandler) -> Generator[None, None, None]:
    token = _handler.set(handler)
    try:
        yield
    finally:
        _handler.reset(token)


@contextmanager
def traced(
    name: str, input: Any = None, user_id: str | None = None, tags: list[str] | None = None,
    session_id: str | None = None,
) -> Generator[Any, None, None]:
    """One trace. Inside another traced block, one step of that trace.

    Traces with the same `session_id` are shown together, as one conversation.
    """
    where = backend()
    if where == "mlflow" and _mlflow_ready():
        import mlflow
        from mlflow.langchain.langchain_tracer import MlflowLangchainTracer

        with mlflow.start_span(name) as span, _recording(MlflowLangchainTracer()):
            span.set_inputs(input)
            mlflow.update_current_trace(user=user_id, session_id=session_id, tags={tag: "true" for tag in tags or []})
            yield _MlflowSpan(span)
    elif where == "langfuse":
        from langfuse import get_client, propagate_attributes
        from langfuse.langchain import CallbackHandler

        with propagate_attributes(trace_name=name, user_id=user_id, session_id=session_id, tags=tags):
            with get_client().start_as_current_observation(name=name, input=input) as span:
                with _recording(CallbackHandler()):
                    yield span
    else:
        yield None


@cache
def _version_id(name: str, params: tuple[tuple[str, str], ...]) -> str | None:
    """The id of this version in MLflow, made on first use. None if MLflow refuses.

    A version's params cannot be changed once written. So the same name with other
    params is a new version, not a wrong label on the old one.
    """
    import mlflow

    try:
        # Tests run in several processes at once: without the lock each would make its own.
        with open(os.path.join(tempfile.gettempdir(), "support-agent-version.lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for found in mlflow.search_logged_models(filter_string=f"name = '{name}'", output_format="list"):
                if found.params == dict(params):
                    return found.model_id
            return mlflow.create_external_model(name=name, params=dict(params), model_type="agent").model_id
    except Exception as e:
        warnings.warn(f"This run has no version in MLflow ({type(e).__name__}: {e})", stacklevel=2)
        return None


def set_version(name: str, params: dict[str, str]) -> None:
    """Link the current trace to this version of the agent. MLflow only.

    mlflow.set_active_model() is not used: it is one setting for the whole program, and
    old and new prompts can run in the same one.
    """
    if backend() == "mlflow":
        import mlflow

        with _connecting:
            version_id = _version_id(name, tuple(params.items()))
        if version_id:
            mlflow.update_current_trace(model_id=version_id)


def add_score(trace_id: str, name: str, good: bool, comment: str = "", session_id: str | None = None) -> None:
    """A yes-or-no result on a trace, with the reason.

    With `session_id` it is about the whole conversation. MLflow wants such a score on the
    conversation's first trace, and shows it for the session.
    """
    if backend() == "mlflow":
        import mlflow

        if not recording():
            flush()  # a finished trace is sent in the background, and MLflow refuses a score for one it does not have yet
        try:
            mlflow.log_feedback(trace_id=trace_id, name=name, value=good, rationale=comment or None,
                                metadata={"mlflow.trace.session": session_id} if session_id else None)
        except Exception as e:  # a lost score must not stop the run it is about
            warnings.warn(f"MLflow did not take the score {name} ({type(e).__name__}: {e})", stacklevel=2)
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
