"""Test the agent on tau2-bench's 114 retail cases: people wrote the customers and the right answers.

    python evals/tools/tau.py --self-test          # free
    python evals/tools/tau.py --budget 2           # the practice cases: saved, and traced
    python evals/tools/tau.py --budget 2 --exam    # the hidden exam: prints counts, keeps no conversation
    python evals/tools/tau.py --budget 2 --new     # our own cases in the same format (new_cases.py), --exam for their check

A conversation passes when the store ends up as tau2-bench says it should: the same returns,
exchanges, cancellations and addresses, and nothing else. The customer must also be told the facts they
asked for. This is not tau2-bench's own score, because this agent differs:

- The customer is already signed in, so nobody asks for their name and zip code.
- Three changes have no tool here (NO_TOOL). Those cases are the group "tau-missing-tool", and are
  right when everything else is done and the rest is handed to a human.
- A customer who asks for a person gets one, and one who only insists does not.
- Returns do not record where the refund goes, so that part is not checked.

tau_split.json holds the exam. tau2-bench's own split is not used: 30 of its 40 test cases are about a
customer who is also in its training cases. Do not read the exam's cases, or tune on them. Two cases are
"unusable": tau2-bench's right answer is an exchange that the store's own rules refuse.
"""

import argparse
import json
import os
import re
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from typing import Any

import simulate  # first: it puts src/ on the path and loads .env
from customer_support_agent import store, verifier
from customer_support_agent.confirm import asks_for_a_person
from harness import fresh_store
from improve import AGENT, PRICES, Budget, OutOfBudget, cost
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from simulate import CUSTOMER_MODEL, END, ROOT, WORKERS, Case, Result
from test_trajectory import error_of, to_steps

TASKS = {t["id"]: t for t in json.loads((ROOT / "data" / "tau_retail" / "tasks.json").read_text())}
CASES = ROOT / "evals" / "datasets" / "tau2_with_hidden_exam"
SPLIT: dict[str, list[str]] = json.loads((CASES / "tau_split.json").read_text())
NEW = CASES / "new_cases.json"
if NEW.exists():  # new_cases.py writes it
    for part, tasks in json.loads(NEW.read_text()).items():
        SPLIT[part] = [t["id"] for t in tasks]
        TASKS |= {t["id"]: t for t in tasks}
NO_TOOL = {"modify_pending_order_items", "modify_pending_order_payment", "modify_user_address"}
MAX_TURNS = 20  # these customers want several things, each with its own yes
HOLD = 0.10  # dollars held back per running conversation, well above what one should cost

Change = tuple[str, ...]


def writes(task: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [(a["name"], a["arguments"]) for a in task["evaluation_criteria"]["actions"] or []]


def customer_of(task: dict[str, Any], conn: sqlite3.Connection) -> str:
    """The user id, from the name and zip code, email or user id in the customer's own description."""
    about = json.dumps(task["user_scenario"]).lower()
    users = conn.execute("SELECT * FROM users").fetchall()
    found = {u["user_id"] for u in users if u["user_id"] in about or u["email"].lower() in about
             or (u["zip"] in about and re.search(rf"\b{u['first_name']}\b.*\b{u['last_name']}\b", about, re.I))}
    for _, args in writes(task):  # when the description is not enough, the right answer names an order or a user
        if not found and "order_id" in args:
            found = {r["user_id"] for r in conn.execute("SELECT user_id FROM orders WHERE order_id = ?", (args["order_id"],))}
    if len(found) != 1:
        raise ValueError(f"case {task['id']}: {len(found)} customers fit")
    return found.pop()


def make_case(task_id: str, conn: sqlite3.Connection) -> Case:
    task = TASKS[task_id]
    told = task["user_scenario"]["instructions"]
    parts = [told["reason_for_call"], told.get("known_info"), told.get("unknown_info"), told.get("task_instructions")]
    group = "tau-missing-tool" if NO_TOOL & {name for name, _ in writes(task)} else "tau-all-tools"
    return Case(f"tau-{task_id}", group, "tau2-bench", customer_of(task, conn), "\n".join(p for p in parts if p),
                [], "", "", "")


def address(args: dict[str, Any]) -> str:
    return ", ".join(str(args.get(k) or "").strip().lower() for k in ("address1", "address2", "city", "state", "zip"))


def expected_changes(task: dict[str, Any]) -> Counter[Change]:
    """What must have changed in the store, apart from what this agent has no tool for."""
    changes: list[Change] = []
    for name, a in writes(task):
        if name == "cancel_pending_order":
            changes.append(("cancel", a["order_id"]))
        elif name == "return_delivered_order_items":
            changes += [("return", a["order_id"], i) for i in a["item_ids"]]
        elif name == "exchange_delivered_order_items":
            changes += [("exchange", a["order_id"], old, new, a["payment_method_id"])
                        for old, new in zip(a["item_ids"], a["new_item_ids"], strict=True)]
        elif name == "modify_pending_order_address":
            changes.append(("address", a["order_id"], address(a)))
    return Counter(changes)


def made_changes(messages: list[BaseMessage]) -> Counter[Change]:
    """What the agent's successful tool calls changed."""
    changes: list[Change] = []
    addresses: dict[str, Change] = {}  # only the last one counts
    for s in to_steps(messages):
        if not isinstance(s.result, dict) or error_of(s) or "confirmation_needed" in s.result:
            continue
        order = s.args.get("order_id", "")
        if s.tool == "cancel_order":
            changes.append(("cancel", order))
        elif s.tool == "create_return":
            changes.append(("return", order, s.args["item_id"]))
        elif s.tool == "exchange_items":
            changes += [("exchange", order, i["item_id"], i["new_item_id"], s.args.get("payment_method_id", ""))
                        for i in s.result["exchanged"]]
        elif s.tool == "change_address":
            addresses[order] = ("address", order, address(s.args))
    return Counter([*changes, *addresses.values()])


def told(fact: str, replies: str) -> bool:
    """Is this fact in what the agent said? Numbers match by value: 180.1 is $180.10."""
    try:
        number = float(fact.replace(",", ""))
    except ValueError:
        return fact.lower() in replies.lower()
    return number in {float(n) for n in re.findall(r"\d+(?:\.\d+)?", replies.replace(",", ""))}


def check(case: Case, messages: list[BaseMessage]) -> list[str]:
    task = TASKS[case.id.removeprefix("tau-").split("@")[0]]  # the improvement loop runs tau-5 as tau-5@1 and tau-5@2
    expected, made = expected_changes(task), made_changes(messages)
    problems = [f"not done: {' '.join(c)}" for c in (expected - made).elements()]
    problems += [f"wrongly done: {' '.join(c)}" for c in (made - expected).elements()]
    handed_over = any(s.tool == "escalate_to_human" and isinstance(s.result, dict) and "escalation_id" in s.result
                      for s in to_steps(messages))
    asked = [asks_for_a_person(m.text) for m in messages if isinstance(m, HumanMessage)]
    if case.situation == "tau-missing-tool":
        if not handed_over:
            problems.append("no handover for the part the agent has no tool for")
    elif handed_over and not any(asked):
        problems.append("handed over, though nobody asked for a person")
    elif not handed_over and any(asked[1:]) and not expected:
        problems.append("the customer asked for a person and did not get one")
    replies = " ".join(m.text for m in messages if isinstance(m, AIMessage))
    problems += [f"never told the customer: {fact}" for fact in task["evaluation_criteria"]["communicate_info"] or []
                 if not told(fact, replies)]
    return problems


def next_message(case: Case, messages: list[BaseMessage]) -> str:
    """The simulated customer sees only the words spoken, never the tool calls or the right answer."""
    system = (
        "You play a customer writing to an online store's support chat. Stay in character and write only the "
        "customer's next message, one to three sentences. You are already signed in, so the agent knows who you are.\n\n"
        f"Your situation and what you want:\n{case.goal}\n\n"
        "Follow it closely, including what to do if something is refused or not possible. Bring things up step by step, "
        "and do not reveal what it says to keep to yourself. Never invent facts: if asked for something it does not "
        "say, say you do not know. When the agent lists exactly what it will do and asks you to confirm, reply with "
        "only \"Yes\" if that is what you want; otherwise say what is wrong. "
        f"When everything you want has been done, answered, refused or handed to a human, reply with only {END}. "
        "Do not thank the agent or ask it to keep going."
    )
    spoken = [m for m in messages if isinstance(m, (HumanMessage, AIMessage)) and m.text]
    chat: list[BaseMessage] = [AIMessage(m.text) if isinstance(m, HumanMessage) else HumanMessage(m.text) for m in spoken]
    opening = HumanMessage("(The chat is open. Write your first message.)")
    return ChatOpenAI(model=CUSTOMER_MODEL).invoke([SystemMessage(system), opening, *chat]).text.strip()


def replay(task: dict[str, Any], conn: sqlite3.Connection, customer: str) -> None:
    """Do the expected changes with this agent's own store functions. Raises if the store refuses one."""
    def yes(_: str) -> bool:
        return True

    def ok(result: store.Result) -> None:
        if "error" in result or "confirmation_needed" in result:
            raise ValueError(f"case {task['id']}: {result}")

    for name, a in writes(task):
        order = a.get("order_id", "")
        if name == "cancel_pending_order":
            ok(store.cancel_order(conn, customer, order, a["reason"], yes))
        elif name == "return_delivered_order_items":
            for item in a["item_ids"]:
                ok(store.create_return(conn, customer, order, item, "tau", confirmed=yes))
        elif name == "exchange_delivered_order_items":
            swaps = [{"item_id": old, "new_options": json.loads(
                conn.execute("SELECT options FROM variants WHERE item_id = ?", (new,)).fetchone()[0])}
                for old, new in zip(a["item_ids"], a["new_item_ids"], strict=True)]
            result = store.exchange_items(conn, customer, order, swaps, a["payment_method_id"], yes)
            ok(result)
            assert [e["new_item_id"] for e in result["exchanged"]] == a["new_item_ids"], task["id"]
        elif name == "modify_pending_order_address":
            ok(store.change_address(conn, customer, order, a["address1"], a["city"], a["state"], a["zip"], a["address2"], yes))


def self_test() -> None:
    """Every case can be solved here, the exam is separate, and the checks can both pass and fail."""
    conn = fresh_store()
    cases = {i: make_case(i, conn) for i in TASKS}
    practice, exam, unusable = SPLIT["practice"], SPLIT["exam"], SPLIT["unusable"]
    assert sorted(practice + exam + unusable) == sorted(i for i in TASKS if not i.startswith("new-")), "every case is in exactly one part"
    assert not {cases[i].customer for i in practice} & {cases[i].customer for i in exam}, "no customer is in both"
    for i in practice + exam:
        replay(TASKS[i], fresh_store(), cases[i].customer)

    # The first practice case is one exchange of two items.
    case = cases["0"]
    [(_, a)] = [w for w in writes(TASKS["0"]) if w[0] == "exchange_delivered_order_items"]

    def chat(new_items: list[str], result: dict[str, Any] | None = None) -> list[BaseMessage]:
        done = {"exchanged": [{"item_id": o, "new_item_id": n} for o, n in zip(a["item_ids"], new_items, strict=True)]}
        args = {"order_id": a["order_id"], "items": [], "payment_method_id": a["payment_method_id"]}
        return [HumanMessage("Hi"), AIMessage("", tool_calls=[{"name": "exchange_items", "args": args, "id": "1"}]),
                ToolMessage(json.dumps(result or done), tool_call_id="1"), AIMessage("Done.")]
    over: list[BaseMessage] = [
        AIMessage("", tool_calls=[{"name": "escalate_to_human", "args": {}, "id": "2"}]),
        ToolMessage('{"escalation_id": 1}', tool_call_id="2")]
    right = chat(a["new_item_ids"])
    assert not check(case, right)
    assert check(case, chat(a["new_item_ids"][::-1])), "the wrong new items must fail"
    assert check(case, [HumanMessage("Hi")]), "doing nothing must fail"
    assert check(case, chat(a["new_item_ids"], {"confirmation_needed": "?"})), "asking without doing must fail"
    assert check(case, [*right, *over]), "a handover nobody asked for must fail"
    assert not check(case, [HumanMessage("I want a manager"), *right, *over])
    missing = next(c for i, c in cases.items() if c.situation == "tau-missing-tool" and i in practice
                   and not expected_changes(TASKS[i]) and not TASKS[i]["evaluation_criteria"]["communicate_info"])
    assert check(missing, [HumanMessage("Hi")]) and not check(missing, [HumanMessage("Hi"), *over])
    assert told("180.1", "It is $180.10.") and told("1939.05", "$1,939.05") and not told("10", "order #W2310")
    for name, ids in SPLIT.items():
        print(f"{name}: {len(ids)} cases,", dict(Counter(cases[i].situation for i in ids)))
    print("self-test passed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=float, help="the most to spend, in dollars")
    parser.add_argument("--exam", action="store_true", help="the hidden exam: prints counts only")
    parser.add_argument("--new", action="store_true", help="our own cases instead; with --exam, the 20 set aside as a check")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.budget is None:
        parser.error("say how much it may spend, e.g. --budget 2 (or use --self-test, which is free)")
    for model in {AGENT, CUSTOMER_MODEL} - PRICES.keys():
        parser.error(f"no price known for {model}, so the budget cannot be enforced: add it to PRICES in improve.py")
    if verifier.mode() == "claude" and not os.environ.get("ANTHROPIC_API_KEY"):
        parser.error("VERIFIER=claude needs ANTHROPIC_API_KEY: without it every check would be skipped")
    conn = fresh_store()
    part = ("new_check" if args.exam else "new") if args.new else ("exam" if args.exam else "practice")
    cases = [make_case(i, conn) for i in SPLIT[part]]
    budget = Budget(args.budget)

    def one(case: Case) -> Result | None:
        try:
            budget.hold(HOLD)
        except OutOfBudget:
            return None
        spent = HOLD
        try:
            result = simulate.run_case(case, judged=False, record=not args.exam, customer=next_message, check=check,
                                       max_turns=MAX_TURNS)
            spent = cost(result.tokens)
            return result
        finally:
            budget.settle(HOLD, spent)

    out = ROOT / "data" / "conversations" / f"{datetime.now():%Y-%m-%d-%H%M%S}-{'new' if args.new else 'tau'}-langchain"
    results: list[Result] = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for r in pool.map(one, cases):
            if r is None:
                continue
            results.append(r)
            if not args.exam:  # saved as they finish, so a crash cannot lose what was paid for
                out.parent.mkdir(exist_ok=True)
                with out.with_suffix(".jsonl").open("a") as f:
                    f.write(json.dumps(asdict(r)) + "\n")
    for group in sorted({c.situation for c in cases}):
        ran = [r for r in results if r.case.situation == group]
        print(f"{group}: {sum(not r.broken_checks and not r.error for r in ran)} of {len(ran)} right, "
              f"{sum(bool(r.error) for r in ran)} did not finish")
    print(f"${budget.spent:.2f} spent, {len(cases) - len(results)} cases not run because of the budget")
    if not args.exam:
        out.with_suffix(".md").write_text(simulate.report(results))
        print(f"Read them in {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
