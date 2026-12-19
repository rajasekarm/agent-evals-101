"""The agent: a LangChain agent, orchestrated by a LangGraph workflow.

Two layers:

- The agent is LangChain's `create_agent`: a model, the tools and the system
  prompt. It runs its own loop of model call -> tool calls -> model call
  until the model answers.
- The workflow is a LangGraph graph with the agent as one node:

      START -> support_agent -> END

  It is the place to add steps around the agent later, such as an input
  guard before it or a retrieval step in week 5.
"""

import json
import os
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, MessagesState, StateGraph

from . import db, store

PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "system.md"
DEFAULT_MODEL = "gpt-5.6-luna"  # OpenAI's low-cost model with tool calling


def make_tools(conn: sqlite3.Connection, customer_id: str) -> list[BaseTool]:
    """Tools bound to one customer.

    `customer_id` is fixed here by the caller. The model never sees it as an
    argument, so it cannot act as a different customer.
    """

    def call(fn: Callable[..., store.Result], **kwargs: str) -> str:
        try:
            result = fn(conn, customer_id, **kwargs)
        except store.PermissionDenied as e:
            result = {"error": "permission_denied", "detail": str(e)}
        except store.PolicyViolation as e:
            result = {"error": "policy_violation", "detail": str(e)}
        return json.dumps(result, default=str)

    @tool
    def get_order(order_id: str) -> str:
        """Look up one of the customer's orders: status, tracking and items.

        Order ids look like '#W2611340'.
        """
        return call(store.get_order, order_id=order_id)

    @tool
    def create_return(order_id: str, item_id: str, reason: str) -> str:
        """Open a return for one item in one of the customer's delivered orders.

        item_id is the item's id from get_order, not its product_id.
        """
        return call(store.create_return, order_id=order_id, item_id=item_id, reason=reason)

    @tool
    def escalate_to_human(summary: str) -> str:
        """Hand the conversation to a human, with a short summary of the issue."""
        return call(store.escalate_to_human, summary=summary)

    # TODO: add a cancel_order tool once store.cancel_order works.
    return [get_order, create_return, escalate_to_human]


def default_model() -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    # Override with AGENT_MODEL: any OpenAI chat model that supports tool calls.
    # Reasoning is off because gpt-5.6-luna rejects tools with reasoning on
    # /v1/chat/completions. To turn it on, switch to use_responses_api=True.
    return ChatOpenAI(
        model=os.environ.get("AGENT_MODEL") or DEFAULT_MODEL, reasoning_effort="none"
    )


def build_agent(model: BaseChatModel, tools: list[BaseTool]) -> Runnable[Any, Any]:
    """The LangChain agent: model + tools + system prompt."""
    return create_agent(model=model, tools=tools, system_prompt=PROMPT.read_text())


def build_workflow(model: BaseChatModel, tools: list[BaseTool]):
    """The LangGraph workflow that orchestrates the agent."""
    workflow = StateGraph(MessagesState)
    workflow.add_node("support_agent", build_agent(model, tools))
    workflow.add_edge(START, "support_agent")
    workflow.add_edge("support_agent", END)
    return workflow.compile()


def run_agent(
    message: str,
    customer_id: str,
    conn: sqlite3.Connection | None = None,
    model: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Run one customer message. Returns the final state: {"messages": [...]}.

    The last message is the agent's answer; the ones before it are the tool
    calls and tool results, in order.
    """
    conn = conn or db.connect()
    workflow = build_workflow(model or default_model(), make_tools(conn, customer_id))
    return workflow.invoke({"messages": [HumanMessage(message)]})
