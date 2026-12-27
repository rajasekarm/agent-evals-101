"""What would the verifier have stopped? Replays saved tau2-bench conversations through it, for free.

    python evals/replay.py data/conversations/*-tau-*.jsonl

No model is called: the saved tool calls run again on a fresh store, and before each question to
the customer the verifier is asked what it thinks. Each objection is compared with tau2-bench's
right answer: a change that is wrong is a catch, a change that is right is a false alarm.

It cannot show what the agent would have done next. Only a real run (evals/tau.py) shows that.
"""

import json
import os
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import tau  # first: it puts src/ on the path
from customer_support_agent import confirm, store, verifier
from customer_support_agent.agent import make_tools
from harness import fresh_store
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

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


def replay(record: dict[str, Any], full_store: sqlite3.Connection) -> list[tuple[str, bool, str]]:
    """Every change put to the customer in one conversation: (check that objects or "", was it right, the change)."""
    customer, conn = record["case"]["customer"], copy_of(full_store)
    expected = tau.expected_changes(tau.TASKS[record["case"]["id"].removeprefix("tau-")])
    graph = StateGraph(MessagesState)  # tools that read the conversation only run inside a graph
    graph.add_node("tools", ToolNode(make_tools(conn, customer)))
    graph.add_edge(START, "tools")
    tools = graph.compile()
    messages: list[BaseMessage] = []
    found: dict[tuple[str, str], tuple[str, bool, str]] = {}
    for who, what in turns(record["transcript"]):
        if who == "CUSTOMER":
            messages.append(HumanMessage(what))
        elif who == "AGENT":
            messages.append(AIMessage(what))
        elif who == "->":
            name, args = what.split("(", 1)
            call = {"name": name, "args": json.loads(args.rstrip()[:-1]), "id": f"call-{len(messages)}"}
            if name == "search_knowledge":
                continue
            messages.append(AIMessage("", tool_calls=[call]))
            os.environ["VERIFIER"] = "off"  # the conversation goes on as it did
            messages = tools.invoke({"messages": messages})["messages"]
            os.environ["VERIFIER"] = "on"
            if confirm.needs_confirmation(messages[-1]):
                change = change_of(conn, customer, name, call["args"])
                doubt = verifier.objection(conn, customer, messages, name, call["args"]) or {"check": "", "about": str(change)}
                found.setdefault((doubt["check"], doubt["about"]), (doubt["check"], not change - expected, str(list(change))))
    return list(found.values())


def main() -> None:
    os.environ.pop("TRACING", None)
    full_store = fresh_store()
    proposals: Counter[tuple[str, bool]] = Counter()
    for path in sys.argv[1:]:
        for line in Path(path).read_text().splitlines():
            record = json.loads(line)
            for check, right, change in replay(record, full_store):
                proposals[check, right] += 1
                if check:
                    print(f"{'FALSE ALARM' if right else 'catch      '} {check:17} {Path(path).stem[11:]} {record['case']['id']} {change}")
    for check in sorted({c for c, _ in proposals} - {""}):
        print(f"{check}: {proposals[check, False]} wrong changes caught, {proposals[check, True]} right ones questioned")
    print(f"no objection: {proposals['', True]} right changes and {proposals['', False]} wrong ones went on to the customer")


if __name__ == "__main__":
    main()
