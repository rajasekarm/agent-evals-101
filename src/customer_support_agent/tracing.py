"""Send what happens in a block of code to Langfuse, if Langfuse keys are set.

    with traced("customer-message", input=message) as span:
        ...                       # every LangChain and LangGraph call in here is recorded
        if span:
            span.update(output=answer)

Without LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY this does nothing and
yields None. LANGFUSE_BASE_URL picks the region or your own server.
"""

import os
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tracers.context import register_configure_hook

# LangChain adds the handler found here to every call, so the agent, the simulated
# customer and the judge are all recorded without passing callbacks to each of them.
_handler: ContextVar[BaseCallbackHandler | None] = ContextVar("langfuse_handler", default=None)
register_configure_hook(_handler, inheritable=True)


def enabled() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


@contextmanager
def traced(
    name: str, input: Any = None, user_id: str | None = None, tags: list[str] | None = None
) -> Generator[Any, None, None]:
    """One trace. Inside another traced block, one step of that trace."""
    if not enabled():
        yield None
        return
    from langfuse import get_client, propagate_attributes
    from langfuse.langchain import CallbackHandler

    with propagate_attributes(trace_name=name, user_id=user_id, tags=tags):
        with get_client().start_as_current_observation(name=name, input=input) as span:
            token = _handler.set(CallbackHandler())
            try:
                yield span
            finally:
                _handler.reset(token)


def flush() -> None:
    """Wait until everything recorded so far has been sent."""
    if enabled():
        from langfuse import get_client

        get_client().flush()
