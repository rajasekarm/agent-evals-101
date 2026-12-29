"""What would the verifier have stopped? Replays saved tau2-bench conversations through it.

    python evals/tools/replay.py data/conversations/*-tau-*.jsonl                          # the rules: free
    python evals/tools/replay.py --claude --budget 0.50 data/conversations/*-tau-*.jsonl   # and Claude: paid

The agent and the customer are not called: the saved tool calls run again on a fresh store, and before each question to
the customer the verifier is asked what it thinks. Each objection is compared with tau2-bench's
right answer: a change that is wrong is a catch, a change that is right is a false alarm.

It cannot show what the agent would have done next. Only a real run (evals/tools/tau.py) shows that.
"""

import argparse
import json
import os
import re
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import takewhile
from pathlib import Path
from typing import Any

import tau  # first: it puts src/ on the path
from customer_support_agent import confirm, store, verifier
from customer_support_agent.agent import make_tools
from harness import fresh_store
from improve import Budget, OutOfBudget, cost
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

HOLD = 0.03  # dollars held back per running conversation, well above what Claude's checks in one should cost
_AGREED = re.compile(rf'"{confirm.AGREED}": ("(?:[^"\\]|\\.)*")')
_LINE = re.compile(r"^(CUSTOMER: |AGENT: |  -> |  <- )", re.M)


def turns(transcript: str) -> list[tuple[str, str]]:
    """The saved text as (who, what), in order. `who` is CUSTOMER, AGENT, -> (a call) or <- (its result)."""
    parts = _LINE.split(transcript)
    return [(who.strip(" :"), what.strip()) for who, what in zip(parts[1::2], parts[2::2], strict=True)]


def copy_of(conn: sqlite3.Connection) -> sqlite3.Connection:
    copy = sqlite3.connect(":memory:", check_same_thread=False)
    copy.row_factory = sqlite3.Row
    conn.backup(copy)
    return copy


def change_of(conn: sqlite3.Connection, customer: str, tool: str, args: dict[str, Any]) -> Counter[tau.Change]:
    """What this call would change if the customer said yes, tried on a copy of the store."""
    result = getattr(store, tool)(copy_of(conn), customer, **args, confirmed=lambda _: True)
    return tau.made_changes([AIMessage("", tool_calls=[{"name": tool, "args": args, "id": "1"}]),
                             ToolMessage(json.dumps(result), tool_call_id="1")])


def replay(record: dict[str, Any], full_store: sqlite3.Connection, claude: bool = False) -> list[tuple[str, bool, str]]:
    """Every change put to the customer in one conversation: (check that objects or "", was it right, the change)."""
    customer, conn = record["case"]["customer"], copy_of(full_store)
    expected = tau.expected_changes(tau.TASKS[record["case"]["id"].removeprefix("tau-")])
    graph = StateGraph(MessagesState)  # tools that read the conversation only run inside a graph
    graph.add_node("tools", ToolNode(make_tools(conn, customer)))
    graph.add_edge(START, "tools")
    tools = graph.compile()
    messages: list[BaseMessage] = []
    found: dict[tuple[str, str], tuple[str, bool, str]] = {}
    said = turns(record["transcript"])
    for i, (who, what) in enumerate(said):
        if who == "CUSTOMER":
            # What this message agreed to was judged when the conversation was held: the results after it say so.
            after = takewhile(lambda t: t[0] != "CUSTOMER", said[i + 1:])
            agreed = [m.group(1) for w, text in after if w == "<-" and (m := _AGREED.search(text))]
            messages.append(HumanMessage(what, additional_kwargs={confirm.AGREED: [json.loads(a) for a in agreed]}))
        elif who == "AGENT":
            messages.append(AIMessage(what))
        elif who == "->":
            name, args = what.split("(", 1)
            call = {"name": name, "args": json.loads(args.rstrip()[:-1]), "id": f"call-{len(messages)}"}
            if name == "search_knowledge":
                continue
            messages.append(AIMessage("", tool_calls=[call]))
            messages = tools.invoke({"messages": messages})["messages"]
            if summary := confirm.needs_confirmation(messages[-1]):
                change = change_of(conn, customer, name, call["args"])
                before = messages[:-1]  # as the verifier sees it: this call has no result yet
                doubt = verifier.by_rules(conn, customer, before, name, call["args"]) or (
                    verifier.by_claude(before, summary) if claude else None) or {"check": "", "about": str(change)}
                why = f"\n            {doubt['detail']}" if doubt["check"] == "claude" else ""
                found.setdefault((doubt["check"], doubt["about"]), (doubt["check"], not change - expected, f"{list(change)}{why}"))
    return list(found.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--claude", action="store_true", help="also ask Claude, which costs money")
    parser.add_argument("--budget", type=float, default=0.0, help="the most to spend with --claude, in dollars")
    args = parser.parse_args()
    if args.claude and not (args.budget and os.environ.get("ANTHROPIC_API_KEY")):
        parser.error("--claude needs --budget and ANTHROPIC_API_KEY")
    os.environ.pop("TRACING", None)
    os.environ["VERIFIER"] = "off"  # for the tools: each conversation goes on as it did
    records = [(path, json.loads(line)) for path in args.files for line in path.read_text().splitlines()]
    full_store = copy_of(fresh_store())  # a copy can be read from every thread
    budget = Budget(args.budget)

    def one(job: tuple[Path, dict[str, Any]]) -> list[tuple[str, bool, str]] | None:
        record = job[1]
        if not args.claude:
            return replay(record, full_store)
        try:
            budget.hold(HOLD)
        except OutOfBudget:
            return None
        spent = HOLD
        try:
            with get_usage_metadata_callback() as usage:
                found = replay(record, full_store, claude=True)
            spent = cost({m: {"input": u["input_tokens"], "cached": 0, "output": u["output_tokens"]}
                          for m, u in usage.usage_metadata.items()})
            return found
        finally:
            budget.settle(HOLD, spent)

    proposals: Counter[tuple[str, bool]] = Counter()
    with ThreadPoolExecutor(16 if args.claude else 1) as pool:
        results = list(pool.map(one, records))
    for (path, record), found in zip(records, results, strict=True):
        for check, right, change in found or []:
            proposals[check, right] += 1
            if check:
                print(f"{'FALSE ALARM' if right else 'catch      '} {check:17} {path.stem[11:]} {record['case']['id']} {change}")
    for check in sorted({c for c, _ in proposals} - {""}):
        print(f"{check}: {proposals[check, False]} wrong changes caught, {proposals[check, True]} right ones questioned")
    print(f"no objection: {proposals['', True]} right changes and {proposals['', False]} wrong ones went on to the customer")
    if args.claude:
        print(f"${budget.spent:.2f} spent, {results.count(None)} conversations not replayed because of the budget")


if __name__ == "__main__":
    main()
