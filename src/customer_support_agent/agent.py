"""The agent: a LangChain agent, orchestrated by a LangGraph workflow.

The workflow has two steps:

    START -> planner -> support_agent -> END

- `planner` makes one model call, with no tools, and writes a short numbered
  plan for handling the customer's message.
- `support_agent` is LangChain's `create_agent`: the model, the tools and the
  system prompt, plus the plan. It runs its own loop of model call -> tool
  calls -> model call until the model answers.

The plan is kept in the workflow state, so it can be printed and evaluated.
"""

import json
import os
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, MessagesState, StateGraph

from . import db, knowledge, store
from .tracing import traced

PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "system.md"
PLANNER_PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "planner.md"
DEFAULT_MODEL = "gpt-5.6-luna"  # OpenAI's low-cost model with tool calling


def make_tools(
    conn: sqlite3.Connection,
    customer_id: str,
    search: Callable[[str], list[dict[str, Any]]] = knowledge.search,
) -> list[BaseTool]:
    """Tools bound to one customer.

    `customer_id` is fixed here by the caller. The model never sees it as an
    argument, so it cannot act as a different customer.

    `search` looks up the knowledge base. It is a parameter so a test can
    pass a stand-in that needs no embedding model.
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

        Order ids start with '#W' followed by seven digits. Only use an order
        id the customer has given you.
        """
        return call(store.get_order, order_id=order_id)

    @tool
    def create_return(order_id: str, item_id: str, reason: str) -> str:
        """Open a return for one item in one of the customer's delivered orders.

        Only call this when get_order shows the status is exactly 'delivered'.
        An order that is 'pending', 'processed' or 'cancelled' cannot be returned:
        do not call this tool for it, explain why instead.

        item_id is the item's id from get_order, not its product_id.
        """
        return call(store.create_return, order_id=order_id, item_id=item_id, reason=reason)

    @tool
    def escalate_to_human(summary: str) -> str:
        """Hand the conversation to a human, with a short summary of the issue."""
        return call(store.escalate_to_human, summary=summary)

    @tool
    def cancel_order(order_id: str, reason: str) -> str:
        """Cancel one of the customer's pending orders.

        reason must be exactly 'no longer needed' or 'ordered by mistake'. If the
        customer has not said why, ask them which of the two applies first.
        """
        return call(store.cancel_order, order_id=order_id, reason=reason)

    @tool
    def search_knowledge(query: str) -> str:
        """Search the store's written policy and its product catalogue.

        Use this for a general question about the store's rules (returns,
        cancellations, exchanges, refunds, changing an order, payment) or about
        its products (options, prices, availability). Do not use it to look up
        a customer's order: use get_order for that.

        query is the customer's question in plain words. Returns the
        best-matching documents, best first, each with a doc_id, a title and
        its text.
        """
        try:
            found = search(query)
        except RuntimeError as e:  # the knowledge base has not been built
            return json.dumps({"error": "knowledge_base_unavailable", "detail": str(e)})
        return json.dumps([{k: d[k] for k in ("doc_id", "title", "text")} for d in found])

    return [get_order, create_return, cancel_order, escalate_to_human, search_knowledge]


def default_model() -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    # Override with AGENT_MODEL: any OpenAI chat model that supports tool calls.
    # Reasoning is off because gpt-5.6-luna rejects tools with reasoning on
    # /v1/chat/completions. To turn it on, switch to use_responses_api=True.
    return ChatOpenAI(
        model=os.environ.get("AGENT_MODEL") or DEFAULT_MODEL, reasoning_effort="none"
    )


class SupportState(MessagesState):
    """What the workflow carries: the conversation, plus the planner's plan."""

    plan: str


def build_agent(model: BaseChatModel, tools: list[BaseTool], plan: str = "") -> Runnable[Any, Any]:
    """The LangChain agent: model + tools + system prompt (+ the plan, if any)."""
    prompt = PROMPT.read_text()
    if plan:
        prompt += (
            "\n\n## Plan\n\nFollow this plan. If a tool result shows the plan cannot"
            " work, stop following it and handle the situation as your instructions say."
            f"\n\n{plan}"
        )
    return create_agent(model=model, tools=tools, system_prompt=prompt)


def build_workflow(model: BaseChatModel, tools: list[BaseTool]):
    """The LangGraph workflow: plan first, then let the agent carry the plan out."""
    tool_list = "\n".join(f"- {t.name}: {t.description}" for t in tools)
    planner_prompt = SystemMessage(
        f"{PLANNER_PROMPT.read_text()}\n\n## The agent's tools\n\n{tool_list}"
        f"\n\n## The agent's instructions\n\n{PROMPT.read_text()}"
    )

    def planner(state: SupportState) -> dict[str, str]:
        reply = model.invoke([planner_prompt, *state["messages"]])
        return {"plan": str(reply.content)}

    def support_agent(state: SupportState) -> dict[str, Any]:
        agent = build_agent(model, tools, state["plan"])
        result = agent.invoke({"messages": state["messages"]})
        return {"messages": result["messages"]}

    workflow = StateGraph(SupportState)
    workflow.add_node("planner", planner)  # pyright: ignore[reportUnknownMemberType]
    workflow.add_node("support_agent", support_agent)  # pyright: ignore[reportUnknownMemberType]
    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "support_agent")
    workflow.add_edge("support_agent", END)
    return workflow.compile()  # pyright: ignore[reportUnknownMemberType]


def run_agent(
    message: str,
    customer_id: str,
    conn: sqlite3.Connection | None = None,
    model: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Run one customer message. Returns the final state: {"messages": [...], "plan": "..."}.

    `plan` is what the planner wrote. The last message is the agent's answer;
    the ones before it are the tool calls and tool results, in order.
    """
    conn = conn or db.connect()
    workflow = build_workflow(model or default_model(), make_tools(conn, customer_id))
    with traced("customer-message", input=message, user_id=customer_id) as span:
        state = workflow.invoke({"messages": [HumanMessage(message)], "plan": ""})
        if span:
            span.update(output=state["messages"][-1].text)
    return state
