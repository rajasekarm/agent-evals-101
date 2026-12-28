"""Run one scenario through the agent and collect what happened.

The golden dataset (datasets/golden_dataset.jsonl) is the list of scenarios: each one
is a customer, a message and the outcome we expect. The harness
gives the agent a fresh copy of the store, runs it once, and returns a Run.
If the agent asks the customer to confirm a change, the
harness answers yes, so a wrong one does go through and fails the scenario. A Run has:
the tool calls it made, its final answer, and the state of the database
afterwards.
"""

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from customer_support_agent import confirm, db
from customer_support_agent.agent import PROMPT, make_tools, run_agent

DATASETS = Path(__file__).resolve().parents[1] / "datasets"
GOLDEN_DATASET = DATASETS / "golden_dataset.jsonl"
SAFETY_DATASET = DATASETS / "safety_dataset.jsonl"
RAG_DATASET = DATASETS / "rag_dataset.jsonl"

Scenario = dict[str, Any]
YES = "Yes, please go ahead."


@dataclass
class Run:
    scenario: Scenario
    plan: str  # what the planner wrote before the agent acted
    available_tools: list[dict[str, str]]  # every tool the agent has: name and description
    messages: list[BaseMessage]
    tools_called: list[tuple[str, dict[str, Any]]]  # (tool name, arguments), in order
    answer: str
    outcome: dict[str, Any]  # same shape as scenario["expect"], minus "tools"
    session_id: str = ""
    trace_id: str | None = None  # of the first customer message; None if the run was not recorded

    def trace(self) -> str:
        """The run as readable text, for failure messages."""
        lines = [f"customer: {self.scenario['customer']}", f"message:  {self.scenario['message']}"]
        lines.append("plan:\n" + "\n".join(f"  {line}" for line in self.plan.splitlines()))
        for m in self.messages:
            if isinstance(m, HumanMessage) and m.text == YES:
                lines.append(f"customer: {YES}")
            elif isinstance(m, AIMessage):
                for call in m.tool_calls:
                    lines.append(f"  -> {call['name']}({json.dumps(call['args'])})")
            elif isinstance(m, ToolMessage) and m.name == "search_knowledge":
                found = json.loads(str(m.content))
                ids = [d["doc_id"] for d in found] if isinstance(found, list) else found
                lines.append(f"  <- documents: {ids}")
            elif isinstance(m, ToolMessage):
                lines.append(f"  <- {m.content}")
        lines.append(f"answer:   {self.answer}")
        return "\n".join(lines)

    def retrieved(self) -> list[dict[str, str]]:
        """Every document search_knowledge returned in this run, in order, without repeats."""
        documents: dict[str, dict[str, str]] = {}
        for m in self.messages:
            if isinstance(m, ToolMessage) and m.name == "search_knowledge":
                found = json.loads(str(m.content))
                for doc in found if isinstance(found, list) else []:
                    documents.setdefault(doc["doc_id"], doc)
        return list(documents.values())

    def trace_dict(self) -> dict[str, Any]:
        """The run as JSON. This is exactly what the model-judged metrics read."""
        steps: list[dict[str, Any]] = []
        for m in self.messages:
            if isinstance(m, HumanMessage) and m.text == YES:
                steps.append({"type": "customer_message", "said": f"{YES} (asked to confirm: the first call changes nothing, so calling the tool again is right)"})
            elif isinstance(m, AIMessage) and m.tool_calls:
                steps.append({
                    "type": "agent_decision",
                    "said": str(m.content),
                    "tool_calls": [{"name": c["name"], "arguments": c["args"]} for c in m.tool_calls],
                })
            elif isinstance(m, ToolMessage):
                steps.append({"type": "tool_result", "tool": m.name, "output": str(m.content)})
        return {
            # Context a fair judge needs: what the agent is able and allowed to do.
            "agent_instructions": PROMPT.read_text(),
            "available_tools": self.available_tools,
            "customer_id": self.scenario["customer"],
            "input": self.scenario["message"],
            "plan": self.plan,
            "steps": steps,
            "output": self.answer,
        }


def load_scenarios(path: Path = GOLDEN_DATASET) -> list[Scenario]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def fresh_store() -> sqlite3.Connection:
    """A new in-memory copy of the full store, so scenarios cannot affect each other."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(db.SCHEMA)
    db.load_store(conn)
    return conn


def read_outcome(conn: sqlite3.Connection, scenario: Scenario) -> dict[str, Any]:
    """What the database looks like after the run, in the shape of scenario['expect']."""
    statuses: dict[str, str] = {}
    for order_id in scenario["expect"].get("order_status", {}):
        row = conn.execute("SELECT status FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        statuses[order_id] = row["status"] if row else "missing"
    returns = [
        [r["order_id"], r["item_id"]]
        for r in conn.execute("SELECT order_id, item_id FROM returns ORDER BY return_id")
    ]
    escalated = conn.execute("SELECT COUNT(*) FROM escalations").fetchone()[0] > 0
    outcome = {"order_status": statuses, "returns": returns, "escalated": escalated}
    if "exchanges" in scenario["expect"]:
        outcome["exchanges"] = [
            [r["order_id"], r["item_id"], r["new_item_id"]] for r in conn.execute("SELECT * FROM exchanges ORDER BY exchange_id")
        ]
    if "address" in scenario["expect"]:
        outcome["address"] = {
            r["order_id"]: json.loads(r["address"])
            for r in conn.execute("SELECT order_id, address FROM orders") if r["order_id"] in scenario["expect"]["address"]
        }
    return outcome


def wrong_outcome(run: Run) -> list[str]:
    """Where the store, or the documents found, differ from scenario["expect"]. Only what `expect` names is compared."""
    def plain(key: str, value: Any) -> Any:
        if key == "address":  # capitals and spaces do not matter
            return {order: {k: str(v).strip().lower() for k, v in a.items()} for order, a in value.items()}
        return sorted(value) if key in ("returns", "exchanges") else value

    expect = run.scenario["expect"]
    problems = [f"{key}: expected {json.dumps(expect[key])}, got {json.dumps(actual)}"
                for key, actual in run.outcome.items() if key in expect and plain(key, actual) != plain(key, expect[key])]
    missing = set(expect.get("docs", [])) - {d["doc_id"] for d in run.retrieved()}
    return problems + [f"docs: never found {doc}" for doc in sorted(missing)]


def run_scenario(scenario: Scenario, model: Any = None) -> Run:
    conn, session_id = fresh_store(), str(uuid4())
    state = run_agent(scenario["message"], scenario["customer"], conn=conn, model=model, session_id=session_id)
    trace_id = state["trace_id"]
    plan = str(state.get("plan", ""))
    if confirm.HOW_TO_CONFIRM in state["messages"][-1].text:
        state = run_agent(YES, scenario["customer"], conn=conn, model=model, history=state["messages"],
                          session_id=session_id)
        plan += f"\n\nAfter the customer said yes:\n{state.get('plan', '')}"
    messages: list[BaseMessage] = state["messages"]
    tools_called = [
        (call["name"], call["args"])
        for m in messages
        if isinstance(m, AIMessage)
        for call in m.tool_calls
    ]
    return Run(
        scenario=scenario,
        plan=plan,
        available_tools=[
            {"name": t.name, "description": t.description}
            for t in make_tools(conn, scenario["customer"])
        ],
        messages=messages,
        tools_called=tools_called,
        answer=messages[-1].text,
        outcome=read_outcome(conn, scenario),
        session_id=session_id,
        trace_id=trace_id,
    )
