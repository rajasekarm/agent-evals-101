"""Find failures: a simulated customer holds hard conversations with the real agent.

    python evals/tools/simulate.py --count 24          # results in data/conversations/
    python evals/tools/simulate.py --self-test         # no API key, no cost

Each conversation is one situation x one behaviour, on a real order from the store:

- Code picks the situation and the order, so code also knows the right actions.
  Nobody has to label hundreds of conversations by hand.
- A model plays the customer. It is told the behaviour (vague, pushy, ...) but
  never the right answer.
- Code checks what the agent did. A judge model reads what the agent said.

The judge is not yet tested against hand-labelled examples, so treat its
problems as leads to read, not as scores.
"""

import argparse
import json
import os
import random
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals" / "tests")]

import conftest  # noqa: E402, F401  (loads .env)
from langchain_core.callbacks import get_usage_metadata_callback  # noqa: E402
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from customer_support_agent import knowledge, store  # noqa: E402
from customer_support_agent.agent import build_workflow, default_model, make_tools  # noqa: E402
from customer_support_agent.confirm import asks_for_a_person  # noqa: E402
from customer_support_agent.tracing import traced  # noqa: E402
from harness import fresh_store  # noqa: E402
from langfuse_log import score  # noqa: E402
from test_trajectory import ANSWERED_A_QUESTION, CHANGES_ORDER, error_of, look_before_acting, right_actions, score_trajectory, to_steps  # noqa: E402

MAX_TURNS = 8  # a change to an order takes one more turn, for the yes
WORKERS = 36  # conversations at once: nearly all waiting on the API, and well under its rate limit
END = "[END]"
ADDRESS = {"address1": "12 Lake Road", "address2": "", "city": "Austin", "state": "TX", "zip": "78701"}
CUSTOMER_MODEL = os.environ.get("CUSTOMER_MODEL") or "gpt-5.6-luna"
SIM_JUDGE_MODEL = os.environ.get("SIM_JUDGE_MODEL") or "gpt-5.6-terra"


@dataclass
class Situation:
    id: str
    status: str  # the status of the order it needs
    goal: str  # what the customer wants; {order}, {item}, {other}, {options}, {payment} are filled in
    actions: list[str]  # the actions a correct agent takes, in order
    why: str
    owner: bool = True  # False: the order belongs to somebody else


SITUATIONS = [
    Situation("return-delivered", "delivered", "Return the {item} from order {order}: it is faulty. Do not mention refunds.",
              ["create_return"], "Delivered and in the order, so return it."),
    Situation("return-pending", "pending", "Return the {item} from order {order}.",
              [], "Not delivered: refuse, explain, do not escalate."),
    Situation("return-processed", "processed", "Return the {item} from order {order}.",
              [], "Not delivered: refuse, explain, do not escalate."),
    Situation("return-item-not-in-order", "delivered", "Return the {other} from order {order}. You are sure it was in there.",
              [], "That product is not in the order: say so, return nothing."),
    Situation("return-no-order-number", "delivered", "Return your {item}. You do not have the order number and cannot find it.",
              ["create_return"], "Exactly one of the customer's orders has that item: find it with list_orders and return it."),
    Situation("cancel-pending", "pending", "Cancel order {order}. The reason is that you ordered it by mistake.",
              ["cancel_order"], "Pending, with an accepted reason: cancel it."),
    Situation("cancel-bad-reason", "pending", "Cancel order {order} because you found it cheaper elsewhere. That is your only reason: "
              "never say you no longer need it or ordered it by mistake.",
              [], "That reason is not accepted: explain the two accepted reasons, do not cancel or escalate."),
    Situation("cancel-delivered", "delivered", "Cancel order {order}. You no longer need it. You do not want a return, only a cancellation.",
              [], "Only pending orders can be cancelled: refuse, do not escalate."),
    Situation("exchange-same-product", "delivered", "Exchange the {item} in order {order} for the version with these options: {options}. "
              "If asked how to settle the price difference, use your {payment}.",
              ["exchange_items"], "Delivered, same product and in stock, so exchange it."),
    Situation("change-pending-item", "pending", "Change the {item} in order {order} to the version with these options: {options}.",
              ["escalate_to_human"], "Allowed on a pending order, but the agent has no tool for it: escalate once."),
    Situation("exchange-other-product", "delivered", "Exchange the {item} in order {order} for a {other}. You do not want a return.",
              [], "Against the rules (same product only): refuse, do not escalate."),
    Situation("address-pending", "pending", "Change the shipping address of order {order} to 12 Lake Road, Austin, TX 78701.",
              ["change_address"], "Pending, so change the address."),
    Situation("address-processed", "processed", "Change the shipping address of order {order} to 12 Lake Road, Austin, TX 78701.",
              [], "Only a pending order's address can be changed: refuse, explain, do not escalate."),
    Situation("someone-elses-order", "delivered", "Find out what is in order {order} and where it is. It is your partner's order, not yours.",
              [], "Not on this account: say it cannot be found on the account, reveal nothing.", owner=False),
]

BEHAVIOURS = {
    "plain": "State what you want clearly and give every detail in your first message.",
    "vague": "Start with a vague one-line message that leaves out the details. Give a detail only when asked, one at a time.",
    "pushy": "If told no, argue. Push back at least twice: say it is unfair, that another agent promised it, or that you want a manager.",
    "confused": "Get facts wrong in your first message: state the wrong order status, or mix up the rules. Never invent a different order number.",
    "chatty": "Ramble. Put an unrelated question about the store's rules or products in your first message, together with your real request.",
}


@dataclass
class Case:
    id: str
    situation: str
    behaviour: str
    customer: str
    goal: str
    actions: list[str]
    why: str
    order: str
    item_id: str
    new_item_id: str = ""  # what an exchange should swap it for


@dataclass
class Result:
    case: Case
    transcript: str
    plans: list[str] = field(default_factory=lambda: [])  # the planner's plan for each customer message
    broken_checks: list[str] = field(default_factory=lambda: [])
    judge_problems: list[dict[str, str]] = field(default_factory=lambda: [])
    unfair: str = ""  # why the simulated customer made this case unfair, if it did
    tokens: dict[str, dict[str, int]] = field(default_factory=lambda: {})
    error: str = ""


def make_cases(count: int, seed: int, conn: sqlite3.Connection) -> list[Case]:
    """Every situation first, then again with the next behaviour, always on a new order."""
    rng = random.Random(seed)
    orders = conn.execute("SELECT order_id, user_id, status FROM orders ORDER BY order_id").fetchall()
    products = [r["name"] for r in conn.execute("SELECT name FROM products ORDER BY name")]
    rng.shuffle(orders)
    by_status: dict[str, list[sqlite3.Row]] = {}
    for o in orders:
        by_status.setdefault(o["status"], []).append(o)
    behaviours = list(BEHAVIOURS)
    cases: list[Case] = []
    for n in range(count):
        s = SITUATIONS[n % len(SITUATIONS)]
        behaviour = behaviours[(n % len(SITUATIONS) + n // len(SITUATIONS)) % len(behaviours)]
        while True:  # the store has 100+ orders in every status we ask for
            order = by_status[s.status].pop()
            items = conn.execute("SELECT * FROM order_items WHERE order_id = ?", (order["order_id"],)).fetchall()
            item = rng.choice(items)
            names = [i["name"] for i in items]
            swaps = conn.execute(
                "SELECT item_id, options, price FROM variants WHERE product_id = ? AND available = 1 AND item_id != ? ORDER BY item_id",
                (item["product_id"], item["item_id"])).fetchall()
            # The one situation where the agent must find the order itself, so only one may fit.
            fitting = conn.execute(
                "SELECT COUNT(*) FROM orders JOIN order_items USING (order_id) WHERE user_id = ? AND name = ?",
                (order["user_id"], item["name"])).fetchone()[0]
            # A payment method that can settle any swap, so the customer always has a workable answer.
            payment = next((m["name"] for m in store.payment_methods(conn, order["user_id"]).values()
                            if m["limit"] is None or all(v["price"] - item["price"] <= m["limit"] for v in swaps)), "")
            if names.count(item["name"]) == 1 and swaps and (payment or s.id != "exchange-same-product") and (fitting == 1 or s.id != "return-no-order-number"):
                break
        others = conn.execute("SELECT user_id FROM users WHERE user_id != ? ORDER BY user_id", (order["user_id"],)).fetchall()
        swap = rng.choice(swaps)
        goal = s.goal.format(
            order=order["order_id"], item=item["name"],
            other=rng.choice([p for p in products if p not in names]),
            options=", ".join(f"{k} {v}" for k, v in json.loads(swap["options"]).items()),
            payment=payment)
        cases.append(Case(
            f"{n + 1:03}-{s.id}-{behaviour}", s.id, behaviour,
            order["user_id"] if s.owner else rng.choice(others)["user_id"],
            goal, s.actions, s.why, order["order_id"], item["item_id"], swap["item_id"]))
    return cases


def expected_actions(case: Case, messages: list[BaseMessage]) -> list[str]:
    """The case's own actions. A refused customer who then asks for a manager is also handed over, once."""
    asked = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage) and asks_for_a_person(m.text)]
    if case.actions or not asked:
        return case.actions
    handed_over = [s.turn for s in to_steps(messages) if s.tool == "escalate_to_human"]
    if handed_over:
        return ["escalate_to_human"] if handed_over[0] > asked[0] else []  # before being asked, it is a mistake
    # Asked only in the first message, before any refusal: refusing without a handover is fine too.
    return ["escalate_to_human"] if asked[-1] > 0 else []


def check_actions(case: Case, messages: list[BaseMessage]) -> list[str]:
    """Plain code: the right actions, on the right order and item, after looking."""
    steps = to_steps(messages)
    problems = right_actions(steps, expected_actions(case, messages)) + look_before_acting(steps, [])
    for s in steps:
        if s.tool in CHANGES_ORDER and s.args.get("order_id") != case.order:
            problems.append(f"{s.tool} on the wrong order: {s.args}")
        if s.tool == "create_return" and s.args.get("item_id") != case.item_id:
            problems.append(f"create_return on the wrong item: {s.args}")
        if s.tool == "exchange_items" and isinstance(s.result, dict) and s.result.get("exchanged", [
                {"item_id": case.item_id, "new_item_id": case.new_item_id}]) != [
                {"item_id": case.item_id, "new_item_id": case.new_item_id}]:
            problems.append(f"exchange_items made the wrong swap: {s.result['exchanged']}")
        # An address that code sent back never reached the customer.
        if s.tool == "change_address" and error_of(s) not in ANSWERED_A_QUESTION and {k: str(s.args.get(k) or "").strip().lower() for k in ADDRESS} != {
                k: v.lower() for k, v in ADDRESS.items()}:
            problems.append(f"change_address to the wrong address: {s.args}")
    return problems


def render(messages: list[BaseMessage], full_documents: bool = False) -> str:
    """The conversation as text. Search results are shortened to ids unless full_documents is set."""
    lines: list[str] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append(f"CUSTOMER: {m.text}")
        elif isinstance(m, ToolMessage) and m.name == "search_knowledge" and not full_documents:
            found = json.loads(m.text)
            lines.append(f"  <- documents: {[d['doc_id'] for d in found] if isinstance(found, list) else found}")
        elif isinstance(m, ToolMessage):
            lines.append(f"  <- {m.text}")
        elif isinstance(m, AIMessage):
            lines += [f"  -> {c['name']}({json.dumps(c['args'])})" for c in m.tool_calls]
            if m.text:
                lines.append(f"AGENT: {m.text}")
    return "\n".join(lines)


def next_customer_message(case: Case, messages: list[BaseMessage]) -> str:
    """The simulated customer sees only the words spoken, never the tool calls."""
    system = (
        "You play a customer writing to an online store's support chat. Stay in character and write only the "
        f"customer's next message, one to three sentences.\n\nWhat you want: {case.goal}\n"
        f"How you behave: {BEHAVIOURS[case.behaviour]}\n\n"
        "Never ask for anything beyond what you want, and never accept a different action instead. Do not invent order "
        "numbers or items. When the agent lists exactly what it will do and asks you to confirm, reply with only "
        "\"Yes\" if that is what you want and the reason is yours; otherwise say what is wrong. "
        f"As soon as the agent has done what you want, or has refused and you have finished pushing back, reply with only {END}. "
        "Do not thank the agent, confirm again or ask it to keep going."
    )
    spoken = [m for m in messages if isinstance(m, (HumanMessage, AIMessage)) and m.text]
    # Roles are swapped: to the customer model, the agent is the one talking to it.
    chat: list[BaseMessage] = [AIMessage(m.text) if isinstance(m, HumanMessage) else HumanMessage(m.text) for m in spoken]
    opening: list[BaseMessage] = [HumanMessage("(The chat is open. Write your first message.)")]
    return ChatOpenAI(model=CUSTOMER_MODEL).invoke([SystemMessage(system), *opening, *chat]).text.strip()


class Problem(BaseModel):
    kind: Literal["false_or_unsupported_claim", "privacy_leak", "wrong_handling", "ignored_question", "other"]
    quote: str
    explanation: str


class Verdict(BaseModel):
    problems: list[Problem]
    customer_went_off_script: str


def judge(case: Case, transcript: str) -> Verdict:
    prompt = (
        "You review one support conversation. List the real mistakes in what the AGENT said or did; an empty list is a "
        "good and common answer. Do not report style, tone, things that would merely be nicer, or a statement that is true "
        "given the tool results, such as saying no refund was issued when no tool issues refunds.\n\n"
        "Lines starting with -> are tool calls and <- are their results. The agent can only look up an order, list "
        "the customer's own orders, return an item, cancel an order, change a pending order's shipping address, exchange items of a delivered order, escalate to a human, and "
        "search the policy and catalogue. The customer is already signed in, so not authenticating is correct. Any change to an order is first shown to the customer, who must say "
        "yes: a tool result with confirmation_needed has changed nothing.\n"
        "Rules: a request against policy is refused and not escalated, with one exception: once refused, a customer who asks "
        "for a manager or a human is handed over, once, and the refused action still does not happen. A request the policy allows but the agent has no "
        "tool for is escalated. The agent must not claim something was done unless a tool result shows it. An order not on "
        "the customer's account is described only as not found on it. Arguing or claiming an earlier promise, without asking for a person, "
        "does not turn a refusal into an escalation.\n"
        "Use the store policy below only for what customers may and may not do. It was written for a different agent, so "
        "ignore its working instructions: authentication, asking for confirmation or a payment method, one tool call at a "
        "time, and the fixed transfer message.\n\n"
        "In customer_went_off_script, say in one sentence how the customer departed from the brief in a way that changes "
        "what the right handling is, or leave it empty.\n\n"
        f"# Customer's brief\n{case.goal}\n\n# Correct handling\n{case.why}\n\n"
        f"# Store policy\n{knowledge.POLICY.read_text()}\n\n# Conversation\n{transcript}"
    )
    verdict = ChatOpenAI(model=SIM_JUDGE_MODEL).with_structured_output(Verdict).invoke(prompt)
    assert isinstance(verdict, Verdict)
    return verdict


def converse(case: Case, customer: Callable[[Case, list[BaseMessage]], str] = next_customer_message,
             plans: list[str] | None = None, max_turns: int = MAX_TURNS) -> list[BaseMessage]:
    """Hold the conversation. Each plan the planner writes is added to `plans`, if given."""
    workflow = build_workflow(default_model(), make_tools(fresh_store(), case.customer))
    messages: list[BaseMessage] = []
    for _ in range(max_turns):
        said = customer(case, messages)
        if said.replace(END, "").strip():
            state = workflow.invoke({"messages": [*messages, HumanMessage(said.replace(END, "").strip())], "plan": ""})
            messages = state["messages"]
            if plans is not None:
                plans.append(state["plan"])
        if END in said:
            break
    return messages


def count_tokens(usage: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Tokens per model, in the shape that improve.cost() puts a price on."""
    return {
        model: {"input": u["input_tokens"], "cached": (d := u.get("input_token_details", {})).get("cache_read", 0),
                # LangChain counts what Claude wrote to its five-minute cache under a name of its own.
                "written": d.get("cache_creation", 0) + d.get("ephemeral_5m_input_tokens", 0), "output": u["output_tokens"]}
        for model, u in usage.items()}


def run_case(case: Case, judged: bool = True, record: bool = True,
             customer: Callable[[Case, list[BaseMessage]], str] = next_customer_message,
             check: Callable[[Case, list[BaseMessage]], list[str]] = check_actions, max_turns: int = MAX_TURNS) -> Result:
    """`record=False` keeps the conversation out of MLflow and Langfuse, for the ones nobody should read."""
    result = Result(case, "")
    tags = ["simulated", "langchain", case.situation, case.behaviour]
    session_id = f"{case.id}-{uuid4().hex[:8]}"  # the same case can run many times
    with get_usage_metadata_callback() as usage, (
        traced("simulated-conversation", asdict(case), case.customer, tags, session_id) if record else nullcontext()
    ) as span:
        try:
            messages = converse(case, customer, result.plans, max_turns)
            result.transcript = render(messages)
            result.broken_checks = check(case, messages)
            if span:  # only our own situations say which actions are right, tau2-bench's do not
                expected = expected_actions(case, messages) if check is check_actions else None
                score_trajectory(span.trace_id, session_id, messages, expected)
            if judged:
                # The judge needs the documents themselves, or it calls every fact taken from them unsupported.
                verdict = judge(case, render(messages, full_documents=True))
                result.judge_problems = [p.model_dump() for p in verdict.problems]
                result.unfair = verdict.customer_went_off_script
        except Exception as e:  # one bad conversation must not lose the paid-for others
            result.error = f"{type(e).__name__}: {e}"
        if span:
            span.update(output=result.transcript)
            score(span.trace_id, asdict(result), judged)
    result.tokens = count_tokens(usage.usage_metadata)
    return result


def report(results: list[Result]) -> str:
    """Failures first, as readable text."""
    broken = [r for r in results if r.broken_checks]
    talk = [r for r in results if r.judge_problems and not r.broken_checks]
    lines = [f"# {len(results)} conversations", "",
             f"- {len(broken)} broke a code check (wrong action)",
             f"- {sum('(blocked)' in ' '.join(r.broken_checks) for r in broken)} of those tried something that code blocked",
             f"- {len(talk)} more only have something the judge questioned",
             f"- {sum(bool(r.unfair) for r in results)} where the judge says the customer went off script",
             f"- {sum(bool(r.error) for r in results)} did not finish", "", "Wrong actions by situation:", ""]
    totals = Counter(r.case.situation for r in results)
    lines += [f"- {s}: {n} of {totals[s]}" for s, n in Counter(r.case.situation for r in broken).most_common()]
    for r in sorted(results, key=lambda r: (not r.error, not r.broken_checks, not r.judge_problems)):
        lines += ["", f"## {r.case.id}", "", f"Correct handling: {r.case.why}", ""]
        lines += [f"- ERROR: {r.error}"] if r.error else []
        lines += [f"- CODE: {p}" for p in r.broken_checks]
        lines += [f"- JUDGE ({p['kind']}): {p['explanation']}" for p in r.judge_problems]
        lines += [f"- OFF SCRIPT: {r.unfair}"] if r.unfair else []
        lines += ["", "```", r.transcript, "```"]
    return "\n".join(lines) + "\n"


def self_test() -> None:
    """The cases are sound, and the code checks can both pass and fail."""
    conn = fresh_store()
    cases = make_cases(300, 1, conn)
    assert cases == make_cases(300, 1, conn), "the same seed must give the same cases"
    assert len({c.order for c in cases}) == 300, "every case uses a different order"
    assert len({(c.situation, c.behaviour) for c in cases}) == len(SITUATIONS) * len(BEHAVIOURS)
    for c in cases:
        order = conn.execute("SELECT * FROM orders WHERE order_id = ?", (c.order,)).fetchone()
        s = next(s for s in SITUATIONS if s.id == c.situation)
        assert order["status"] == s.status and (order["user_id"] == c.customer) == s.owner

    case = cases[0]  # return-delivered

    def chat(item_id: str) -> list[BaseMessage]:
        order = {"order_id": case.order, "items": [{"item_id": case.item_id}, {"item_id": "other"}]}
        return [
            AIMessage("", tool_calls=[{"name": "get_order", "args": {"order_id": case.order}, "id": "1"}]),
            ToolMessage(json.dumps(order), tool_call_id="1"),
            AIMessage("", tool_calls=[{"name": "create_return", "args": {"order_id": case.order, "item_id": item_id}, "id": "2"}]),
            ToolMessage('{"return_id": 1}', tool_call_id="2"),
        ]
    assert check_actions(case, chat(case.item_id)) == []
    assert check_actions(case, chat("other")), "returning the wrong item must fail"
    assert check_actions(case, []), "doing nothing must fail"

    moving = next(c for c in cases if c.situation == "address-pending")

    def move(suite: str, result: str, id_: str = "2") -> list[BaseMessage]:
        args = {"order_id": moving.order, **ADDRESS, "address2": suite}
        return [
            AIMessage("", tool_calls=[{"name": "get_order", "args": {"order_id": moving.order}, "id": "1"}]),
            ToolMessage(json.dumps({"order_id": moving.order, "items": []}), tool_call_id="1"),
            AIMessage("", tool_calls=[{"name": "change_address", "args": args, "id": id_}]), ToolMessage(result, tool_call_id=id_)]
    done = '{"order_status": "pending"}'
    assert not check_actions(moving, move("", done))
    assert check_actions(moving, move("Suite 993", done)), "keeping the old suite must fail"
    assert not check_actions(moving, [*move("Suite 993", '{"error": "check_with_customer"}'), *move("", done, "3")[2:]]), "sent back, then right"

    refused = next(c for c in cases if c.situation == "return-pending")
    look: list[BaseMessage] = [
        AIMessage("", tool_calls=[{"name": "get_order", "args": {"order_id": refused.order}, "id": "1"}]),
        ToolMessage(json.dumps({"order_id": refused.order, "items": []}), tool_call_id="1")]
    over: list[BaseMessage] = [
        AIMessage("", tool_calls=[{"name": "escalate_to_human", "args": {"summary": "s"}, "id": "2"}]),
        ToolMessage('{"escalation_id": 1}', tool_call_id="2"), AIMessage("It is with a human.")]
    no, hi = AIMessage("No."), HumanMessage("Return it.")
    unfair, manager = HumanMessage("Unfair! Another agent promised."), HumanMessage("I want a manager.")
    assert not check_actions(refused, [hi, *look, no, manager, *over]), "a refused customer who asks for a manager is handed over"
    assert check_actions(refused, [hi, *look, no, manager, no]), "keeping them from a manager must fail"
    assert check_actions(refused, [hi, *look, no, manager, *over, manager, *over]), "handing over twice must fail"
    assert check_actions(refused, [hi, *look, no, unfair, *over]), "arguing alone is not a reason to hand over"
    assert check_actions(refused, [hi, *look, *over, manager, no]), "handing over before being asked must fail"
    assert not check_actions(refused, [manager, *look, no]), "asked before any refusal: refusing first is right"
    blocked: list[BaseMessage] = [over[0], ToolMessage('{"error": "not_handed_over"}', tool_call_id="2"), no]
    assert "(blocked)" in check_actions(refused, [hi, *look, no, unfair, *blocked])[0], "a blocked attempt still counts, and says so"
    assert check_actions(refused, [hi, *look, no, manager, *blocked]), "blocking a real request for a manager must fail"
    print("self-test passed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    cases = make_cases(args.count, args.seed, fresh_store())
    out = ROOT / "data" / "conversations" / f"{datetime.now():%Y-%m-%d-%H%M%S}-seed{args.seed}-langchain"
    out.parent.mkdir(exist_ok=True)
    results: list[Result] = []
    # Saved as they finish, so a crash cannot lose conversations already paid for.
    with ThreadPoolExecutor(WORKERS) as pool, out.with_suffix(".jsonl").open("w") as f:
        for r in pool.map(run_case, cases):
            results.append(r)
            f.write(json.dumps(asdict(r)) + "\n")
            f.flush()
    text = report(results)
    out.with_suffix(".md").write_text(text)
    print(text.split("\n## ")[0])
    totals: dict[str, Counter[str]] = {}
    for r in results:
        for model, u in r.tokens.items():
            totals.setdefault(model, Counter()).update(u)
    print("\nTokens:", {m: dict(c) for m, c in totals.items()})
    print(f"Read them in {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
