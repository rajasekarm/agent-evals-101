"""The agent: a LangChain agent, orchestrated by a LangGraph workflow.

The workflow has three steps:

    START -> carry_out -> planner -> support_agent -> END

- `carry_out` looks whether a change is waiting for the customer's yes. If so, one small
  model call judges whether their message agrees to it. Code then makes that change, and
  the next two steps see the result.
- `planner` makes one model call, with no tools, and writes a short numbered
  plan for handling the customer's message.
- `support_agent` is LangChain's `create_agent`: the model, the tools and the
  system prompt, plus the plan. It runs its own loop of model call -> tool
  calls -> model call until the model answers.

The plan is kept in the workflow state, so it can be printed and evaluated.

Changing an order in any way needs the customer's yes, and a refused customer is handed to
a human only if they asked for a person. Both are enforced in code, not left to the
prompts: see confirm.py.
"""

import json
import os
import re
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast

from langchain.agents import create_agent
from langchain.tools import ToolRuntime
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict  # pydantic needs this one before Python 3.12

from . import confirm, db, knowledge, store, verifier, version
from .tracing import recording, set_version, traced

PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "system.md"
PLANNER_PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "planner.md"
DEFAULT_MODEL = "gpt-5.6-luna"  # OpenAI's low-cost model with tool calling
CACHE = {"type": "ephemeral"}  # Claude keeps it for five minutes after its last use


class Swap(TypedDict):
    """One item to exchange, and only the options that should be different."""

    item_id: str
    new_options: dict[str, str]


def _orders_in(*texts: str | None) -> set[str]:
    return {o for t in texts for o in re.findall(r"#W\d{7}", t or "")}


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

    def call(fn: Callable[..., store.Result], **kwargs: Any) -> str:
        try:
            result = fn(conn, customer_id, **kwargs)
        except store.PermissionDenied as e:
            result = {"error": "permission_denied", "detail": str(e)}
        except store.PolicyViolation as e:
            result = {"error": "policy_violation", "detail": str(e)}
        return json.dumps(result, default=str)

    def change(fn: Callable[..., store.Result], runtime: ToolRuntime, **kwargs: Any) -> str:
        """Change an order, if the customer said yes to exactly this.

        That is judged from the conversation itself, so the model cannot claim a yes that was not given.
        """
        if confirm.already_done(runtime.state["messages"], fn.__name__, kwargs):
            return json.dumps({"already_done": "This was done just now, after the customer's yes. Tell them."})
        agreed: list[str] = []

        def confirmed(summary: str) -> bool:
            if ok := confirm.confirmed(runtime.state["messages"], summary):
                agreed.append(summary)
            return ok

        result = json.loads(call(fn, **kwargs, confirmed=confirmed))
        # The rules allow it and the customer has not agreed yet: is it what they asked for?
        # "Already going there" may also mean that the wrong address was taken for the new one.
        summary = result.get("confirmation_needed", "")
        if (summary or result.get("error") == "address_unchanged") and (
                doubt := verifier.objection(conn, customer_id, runtime.state["messages"], fn.__name__, kwargs, summary)):
            result = doubt
        return json.dumps({**result, confirm.AGREED: agreed[0]} if agreed and "error" not in result else result)

    def gone(runtime: ToolRuntime, order_id: str, item_ids: list[str], reason: str = "") -> str | None:
        """The refusal for an item the customer no longer has. A return and an exchange both need it sent back."""
        for item in store.get_order(conn, customer_id, order_id).get("items", []):
            if item["item_id"] in item_ids and confirm.lost(runtime.state["messages"], item["name"], reason):
                return json.dumps({"error": "policy_violation", "detail": (
                    f"The customer said the {item['name']} is lost, stolen or thrown away. It would have to be sent back, so it "
                    "cannot be returned, refunded or exchanged, and a new one cannot be ordered here. If they still have "
                    "it, or mean another one, they can say so.")})
        return None

    def named_instead(messages: list[BaseMessage], order_id: str, item_id: str) -> str | None:
        """The product the customer named, if this order does not have it and they never named this item."""
        last = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        said = [m.text.lower() for m in messages if isinstance(m, HumanMessage)]
        items = store.get_order(conn, customer_id, order_id).get("items", [])
        chosen = next((i["name"] for i in items if i["item_id"] == item_id), None)
        if chosen is None or any(chosen.lower().rstrip("s") in s for s in said):
            return None
        products = {r["name"] for r in conn.execute("SELECT name FROM products")} - {i["name"] for i in items}
        # After "do you mean the Tea Kettle?", only what they say to that counts. This only lets the agent ask:
        # nothing is returned without their yes.
        if last and chosen.lower() in messages[last - 1].text.lower():
            said = said[-1:]
        return next((p for p in sorted(products) if any(re.search(rf"\b{re.escape(p.lower())}\b", s) for s in said)), None)

    @tool
    def get_order(order_id: str) -> str:
        """Look up one of the customer's orders: status, tracking, shipping address, items and their total price.

        Order ids start with '#W' followed by seven digits. Only use an order
        id the customer has given you or list_orders has shown.
        """
        order = json.loads(call(store.get_order, order_id=order_id))
        if "status" in order:
            order["allowed_now"] = store.ALLOWED_NOW.get(order["status"], "")
            # People name the wrong order. With the others in sight, the agent can say where the item is.
            order["other_orders"] = {o["order_id"]: f"{o['status']}: {', '.join(o['items'])}"
                                     for o in store.list_orders(conn, customer_id)["orders"] if o["order_id"] != order_id}
        return json.dumps(order)

    @tool
    def list_orders() -> str:
        """List the signed-in customer's own orders, each one's id, status, tracking, address and item names, and their default address.

        Use this when the customer has not given an order number, to find the
        order they mean. It has no item ids and no dates: use get_order for the
        details of an order before acting on it.
        """
        return call(store.list_orders)

    @tool
    def create_return(order_id: str, item_id: str, reason: str, runtime: ToolRuntime, refund_to: str = "") -> str:
        """Open a return for one item in one of the customer's delivered orders.

        Only call this when get_order shows the status is 'delivered', or 'return
        requested' when another item of that order is already being returned.
        An order that is 'pending', 'processed' or 'cancelled' cannot be returned:
        do not call this tool for it, explain why instead.

        item_id is the item's id from get_order, not its product_id.

        The refund goes to the original payment method. If the customer wants it
        on a gift card they have, refund_to is that card's payment_method_id from
        refund_can_go_to in get_order. Nothing else is allowed.

        The first call changes nothing: it returns confirmation_needed, and the
        customer is shown exactly what will happen and asked to say yes. After
        their yes, call it again with the same order_id and item_id.
        """
        if other := named_instead(runtime.state["messages"], order_id, item_id):
            return json.dumps({"error": "customer_named_another_item", "detail": (
                f"The customer asked for {other}, which is not in this order. Do not offer another item in its "
                "place: say what the order does contain, and which of their other orders has it, if any.")})
        if refusal := gone(runtime, order_id, [item_id], reason):
            return refusal
        return change(store.create_return, runtime, order_id=order_id, item_id=item_id, reason=reason,
                      refund_to=refund_to)

    @tool
    def escalate_to_human(
        reason: Literal["change_items_of_pending_order", "change_payment_of_pending_order", "change_default_address",
                        "customer_asked_for_a_person"],
        summary: str, runtime: ToolRuntime, order_id: str = "", items: list[Swap] | None = None,
    ) -> str:
        """Hand the conversation to a human, with a short summary of the issue.

        There are only four reasons:
        - change_items_of_pending_order: other options for an item of a pending
          order. Not for removing an item or cancelling. Needs order_id, and
          items as in exchange_items: item_id from get_order, and new_options
          with only what should be different. If you do not know the options,
          because they want the cheapest one or gave an item id, leave
          new_options empty: the result lists what is in stock. It hands over
          only what is in stock, and returns the price difference and what is
          left on a gift card. If the customer adds another item of the order
          later, call it again with all the items.
        - change_payment_of_pending_order: needs order_id.
        - change_default_address: the address in the customer's profile, not the
          address of an order.
        - customer_asked_for_a_person: the customer's own words ask for a
          manager, a human or an escalation. Code checks this. Give the
          order_id if it is about an order: that tells a new request from one
          that a human already has.

        If none of them fits, do not call this tool. A customer who argues or
        repeats a refused request has not asked for a person: refuse again.
        """
        messages = runtime.state["messages"]
        results = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage) and "escalation_id" in m.text]
        done = {cast(ToolMessage, messages[i]).tool_call_id for i in results}
        earlier = [c["args"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls
                   if c["name"] == "escalate_to_human" and c["id"] in done]
        same = [a for a in earlier if (a.get("reason"), a.get("order_id", "")) == (reason, order_id)]
        known = {i["item_id"] for a in same for i in a.get("items") or []}
        another_item = bool(known) and not {i["item_id"] for i in items or []} <= known
        # Once per request. Someone who asks for a person again has a new request only if it is about another order.
        # ponytail: a second request about the same order is not told apart, so the detail below does not claim it is.
        another_order = _orders_in(order_id, summary) - {o for a in earlier for o in _orders_in(a.get("order_id"), a.get("summary"))}
        if earlier and (not another_order if reason == "customer_asked_for_a_person" else same and not another_item):
            return json.dumps({"error": "already_handed_over", "a_human_has": [a.get("summary", "") for a in earlier], "detail": (
                "Nothing new was handed over now. If the customer means what a human already has, tell them so. If they mean "
                "something else, do not say it is with a human.")})
        # The words that led to the last handover do not ask for this one.
        return call(store.escalate_to_human, reason=reason, summary=summary, order_id=order_id, items=items,
                    asked_for_a_person=confirm.asked_for_a_person(messages[results[-1]:] if results else messages))

    @tool
    def cancel_order(order_id: str, reason: str, runtime: ToolRuntime) -> str:
        """Cancel one of the customer's pending orders.

        reason must be exactly 'no longer needed' or 'ordered by mistake'. If the
        customer has not said why, ask them which of the two applies first.

        The first call changes nothing: it returns confirmation_needed, and the
        customer is shown exactly what will happen and asked to say yes. After
        their yes, call it again with the same order_id and reason.
        """
        return change(store.cancel_order, runtime, order_id=order_id, reason=reason)

    @tool
    def change_address(
        order_id: str, address1: str, city: str, state: str, zip: str, runtime: ToolRuntime, address2: str = "",
    ) -> str:
        """Change the shipping address of one of the customer's pending orders.

        Only call this when get_order shows the status is exactly 'pending'.
        It changes this order only, not the customer's default address.

        Pass the address as the customer wrote it. address1 is the street and
        number, address2 the apartment or suite if they gave one, state the
        two-letter code. For a new address without a suite, leave address2 empty:
        the old suite does not move with them. If they change only a part, such as the suite, take the
        rest from the order's shipping_address. If they mean the address of
        another of their orders or their default address, look it up. Ask only
        for what is still missing.

        The first call changes nothing: it returns confirmation_needed, and the
        customer is shown exactly what will happen and asked to say yes. After
        their yes, call it again with the same arguments.
        """
        return change(store.change_address, runtime, order_id=order_id, address1=address1, address2=address2, city=city,
                      state=state, zip=zip)

    @tool
    def exchange_items(
        order_id: str, items: list[Swap], runtime: ToolRuntime, payment_method_id: str = "",
    ) -> str:
        """Exchange items of one of the customer's delivered orders for other options of the same product.

        Only call this when get_order shows the status is exactly 'delivered'.
        An order can be exchanged only once, so pass every item to swap in one
        call. It cannot change an item for a different product.

        For each item, item_id is its id from get_order, and new_options holds
        only what should be different, with the option names get_order shows:
        {"size": "large"}. Any option get_order shows can change, the brand
        included. If the customer has not said what they want instead, ask. If
        an option is not recognised, the result lists the real ones: ask which
        one they mean. If that version is not in stock, the result lists those
        that are.

        payment_method_id pays or receives the price difference. Leave it out
        to be told the difference and the customer's payment methods.

        The first complete call changes nothing: it returns
        confirmation_needed, and the customer is shown exactly what will happen
        and asked to say yes. After their yes, call it again with the same
        arguments.
        """
        if refusal := gone(runtime, order_id, [i["item_id"] for i in items]):
            return refusal
        return change(store.exchange_items, runtime, order_id=order_id, items=items, payment_method_id=payment_method_id)

    @tool
    def add_up(amounts: list[float]) -> str:
        """Add up amounts of money. Use a minus sign for an amount to take off.

        Always use this for a total, a difference or a refund over several items
        or orders: never work it out yourself. The amounts must come from tool
        results.
        """
        return json.dumps({"total": round(sum(amounts), 2)})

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

    return [get_order, list_orders, create_return, cancel_order, change_address, exchange_items,
            escalate_to_human, add_up, search_knowledge]


def default_model() -> BaseChatModel:
    """The model AGENT_MODEL names: a Claude model, or any OpenAI chat model that supports tool calls."""
    name = os.environ.get("AGENT_MODEL") or DEFAULT_MODEL
    if name.startswith("claude"):
        from langchain_anthropic import ChatAnthropic

        # Claude thinks before it answers, and newer models cannot turn that off: effort sets how much.
        # OpenAI caches prompts by itself; Claude does it when asked. This caches the conversation, see also _system.
        return ChatAnthropic(  # pyright: ignore[reportCallIssue]
            model=name, effort="medium", max_tokens=8000, model_kwargs={"cache_control": CACHE})
    from langchain_openai import ChatOpenAI

    # Reasoning is off because gpt-5.6-luna rejects tools with reasoning on
    # /v1/chat/completions. To turn it on, switch to use_responses_api=True.
    return ChatOpenAI(model=name, reasoning_effort="none")


def _is_claude(model: BaseChatModel) -> bool:
    return model._llm_type == "anthropic-chat"


def _system(model: BaseChatModel, fixed: str, changing: str = "") -> SystemMessage:
    """The instructions. For Claude, the part that never changes is marked, so every conversation reuses it from the cache."""
    if not _is_claude(model):
        return SystemMessage(fixed + changing)
    blocks: list[str | dict[str, Any]] = [{"type": "text", "text": fixed, "cache_control": CACHE}]
    return SystemMessage(blocks + ([{"type": "text", "text": changing}] if changing else []))


class SupportState(MessagesState):
    """What the workflow carries: the conversation, plus the planner's plan."""

    plan: str


def build_agent(model: BaseChatModel, tools: list[BaseTool], plan: str = "") -> Runnable[Any, Any]:
    """The LangChain agent: model + tools + system prompt (+ the plan, if any)."""
    if plan:
        plan = (
            "\n\n## Plan\n\nFollow this plan. If a tool result shows the plan cannot"
            " work, stop following it and handle the situation as your instructions say."
            f"\n\n{plan}"
        )
    return create_agent(model=model, tools=tools, system_prompt=_system(model, PROMPT.read_text(), plan))


def build_workflow(model: BaseChatModel, tools: list[BaseTool]):
    """The LangGraph workflow: do what the customer just agreed to, plan the rest, then let the agent follow the plan."""
    tool_list = "\n".join(f"- {t.name}: {t.description}" for t in tools)
    planner_prompt = _system(
        model, f"{PLANNER_PROMPT.read_text()}\n\n## The agent's tools\n\n{tool_list}"
        f"\n\n## The agent's instructions\n\n{PROMPT.read_text()}"
    )

    # Claude is given the tools whenever the conversation holds tool calls, but the planner may not use them.
    planning = model.bind_tools(tools, tool_choice={"type": "none"}) if _is_claude(model) else model

    def judge(shown: str, reply: str, proposals: list[str]) -> list[str]:
        return confirm.agreed_to(model, shown, reply, proposals)

    def carry_out(state: SupportState) -> dict[str, Any]:
        if recording():  # here and not in run_agent, because the simulator runs the workflow itself
            set_version(*version.describe(
                "langchain", model, tools, {p.name: p.read_text() for p in (PROMPT, PLANNER_PROMPT)},
                build_agent(model, tools).config["recursion_limit"]))
        before, node = list[BaseMessage](state["messages"]), ToolNode(tools)
        messages = confirm.mark_agreed(before, judge)
        if messages is before:  # nothing was waiting for a yes
            return {"messages": []}
        start = len(messages) - 1  # the marked message replaces the one with the same id
        for name, args in confirm.agreed_calls(messages):
            messages.append(AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"agreed-{len(messages)}"}]))
            messages += node.invoke({"messages": messages})["messages"]
        return {"messages": messages[start:]}

    def planner(state: SupportState) -> dict[str, str]:
        return {"plan": planning.invoke([planner_prompt, *state["messages"]]).text}

    def support_agent(state: SupportState) -> dict[str, Any]:
        plan = state["plan"]
        if isinstance(state["messages"][-1], HumanMessage):  # carry_out did nothing
            plan += f"\n\n{confirm.NOTHING_YET}"
        messages = build_agent(model, tools, plan).invoke({"messages": state["messages"]})["messages"]
        if messages[-1].response_metadata.get("stop_reason") == "refusal":
            raise RuntimeError("Claude's safety check declined to answer")
        # Claude's thinking only fits the exact instructions it was made with, and the plan in them changes with
        # every customer message. So it stays within one turn, and only the text and the tool calls are kept.
        messages = [m.model_copy(update={"content": m.text}) if isinstance(m, AIMessage) else m for m in messages]
        # Code adds the question, so the customer always sees exactly what they are agreeing to.
        return {"messages": confirm.ask(confirm.take_back(messages, judge), new_from=len(state["messages"]))}

    workflow = StateGraph(SupportState)
    workflow.add_node("carry_out", carry_out)  # pyright: ignore[reportUnknownMemberType]
    workflow.add_node("planner", planner)  # pyright: ignore[reportUnknownMemberType]
    workflow.add_node("support_agent", support_agent)  # pyright: ignore[reportUnknownMemberType]
    workflow.add_edge(START, "carry_out")
    workflow.add_edge("carry_out", "planner")
    workflow.add_edge("planner", "support_agent")
    workflow.add_edge("support_agent", END)
    return workflow.compile()  # pyright: ignore[reportUnknownMemberType]


def run_agent(
    message: str,
    customer_id: str,
    conn: sqlite3.Connection | None = None,
    model: BaseChatModel | None = None,
    history: list[BaseMessage] | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Run one customer message. Returns the final state: {"messages": [...], "plan": "...", "trace_id": ...}.

    To continue a conversation, such as answering a request to confirm, pass the
    messages of the previous call as `history`. Give every call of one conversation the
    same `session_id`, any text of your own, and MLflow shows their traces together.

    `plan` is what the planner wrote. The last message is the agent's answer;
    the ones before it are the tool calls and tool results, in order. `trace_id` is None
    if the run was not recorded.
    """
    conn = conn or db.connect()
    workflow = build_workflow(model or default_model(), make_tools(conn, customer_id))
    with traced("customer-message", input=message, user_id=customer_id, session_id=session_id) as span:
        state = workflow.invoke({"messages": [*(history or []), HumanMessage(message)], "plan": ""})
        if span:
            span.update(output=state["messages"][-1].text)
    return {**state, "trace_id": span.trace_id if span else None}
