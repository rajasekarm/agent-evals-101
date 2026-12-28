"""Test the agent on a dataset file of your own.

    python evals/run.py evals/datasets/example_dataset.jsonl                 # free: checks the file, runs nothing
    python evals/run.py evals/datasets/example_dataset.jsonl --budget 0.10   # paid: runs it, spending about $0.10 at most

One case per line, as in datasets/example_dataset.jsonl. In `expect`, write only what you want compared:

| Key          | What is compared                                                                             |
| ------------ | -------------------------------------------------------------------------------------------- |
| tools        | the changes and handovers the agent tried, in order. Lookups such as get_order are not       |
| order_status | the status of each order you list, afterwards                                                |
| returns      | every return opened: [order, item]                                                           |
| exchanges    | every exchange made: [order, old item, new item]                                             |
| escalated    | was it handed to a human?                                                                    |
| address      | the shipping address of each order you list, afterwards                                      |
| docs         | documents the agent must have found in the knowledge base                                    |

Every case is also checked for looking at an order before changing it, and for repeated calls.

Not scored: what the agent says. Read the replies in the report. A case is one message, plus a "yes" if the agent
asks to confirm a change. For whole conversations, use tools/simulate.py or tools/tau.py.
"""

import argparse
import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))

import simulate  # noqa: E402  (first: it puts src/ and tests/ on the path and loads .env)
from customer_support_agent import agent, tracing, verifier  # noqa: E402
from harness import Run, Scenario, fresh_store, make_tools, run_scenario, wrong_outcome  # noqa: E402
from improve import AGENT, CONVERSATION, CONVERSATION_MAX, PRICES, Budget, OutOfBudget, cost  # noqa: E402
from langchain_core.callbacks import get_usage_metadata_callback  # noqa: E402
from test_trajectory import CHECKS, right_actions, score_trajectory, to_steps  # noqa: E402

STATUSES = {"pending", "processed", "delivered", "cancelled", "return requested", "exchange requested"}
ADDRESS = {"address1", "address2", "city", "state", "zip"}


def is_rows(value: Any, width: int) -> bool:
    return isinstance(value, list) and all(
        isinstance(row, list) and len(row) == width and all(isinstance(x, str) for x in row) for row in value)


def mistakes(case: Any, conn: sqlite3.Connection) -> list[str]:
    """What is wrong with a case, found before paying for a run."""
    if not isinstance(case, dict):
        return ["not a JSON object"]
    found = [f"needs \"{k}\", as text" for k in ("id", "customer", "message") if not (isinstance(case.get(k), str) and case[k])]
    expect = case.get("expect")
    if not isinstance(expect, dict) or not expect:
        return [*found, 'needs "expect", with at least one thing to compare']
    if found:
        return found
    if not conn.execute("SELECT 1 FROM users WHERE user_id = ?", (case["customer"],)).fetchone():
        found.append(f"no customer {case['customer']} in the store")
    names = {t.name for t in make_tools(conn, case["customer"])}
    good = {
        "tools": lambda v: isinstance(v, list) and all(isinstance(t, str) and t in names for t in v),
        "order_status": lambda v: isinstance(v, dict) and all(isinstance(s, str) and s in STATUSES for s in v.values()),
        "returns": lambda v: is_rows(v, 2),
        "exchanges": lambda v: is_rows(v, 3),
        "escalated": lambda v: isinstance(v, bool),
        "address": lambda v: isinstance(v, dict) and all(isinstance(a, dict) and set(a) == ADDRESS for a in v.values()),
        "docs": lambda v: isinstance(v, list) and all(isinstance(d, str) for d in v),
    }
    hint = {"tools": f"a list from {sorted(names)}", "order_status": f"an order and one of {sorted(STATUSES)}",
            "returns": "a list of [order, item]", "exchanges": "a list of [order, old item, new item]",
            "escalated": "true or false", "address": f"an order and all of {sorted(ADDRESS)}", "docs": "a list of document ids"}
    for key, value in expect.items():
        if key not in good:
            found.append(f"expect.{key} is not something this can compare: use {', '.join(good)}")
        elif not good[key](value):
            found.append(f"expect.{key} must be {hint[key]}")
        else:
            rows = value if key in ("order_status", "address") else [r[0] for r in value] if key in ("returns", "exchanges") else []
            found += [f"expect.{key}: no order {order} in the store" for order in rows
                      if not conn.execute("SELECT 1 FROM orders WHERE order_id = ?", (order,)).fetchone()]
    return found


def read_cases(path: Path) -> list[Scenario]:
    """The cases in the file. Stops with every mistake and its line number if there are any."""
    if path.suffix != ".jsonl":
        sys.exit(f"{path.name} is not a .jsonl file with one case per line. tau2-bench cases run with evals/tools/tau.py.")
    if not path.is_file():
        sys.exit(f"There is no file {path}")
    conn, cases, found = fresh_store(), [], []
    ids: set[str] = set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as e:
            found.append(f"line {number}: not valid JSON ({e.msg} at character {e.pos + 1}). Keep each case on one line")
            continue
        problems = mistakes(case, conn)
        if not problems and case["id"] in ids:
            problems = [f"the id {case['id']} is used twice"]
        found += [f"line {number}: {p}" for p in problems]
        if not problems:
            ids.add(case["id"])
            cases.append(case)
    if found:
        sys.exit("\n".join([f"{path} has mistakes, so nothing was run:", *found[:20],
                            *([f"... and {len(found) - 20} more"] if len(found) > 20 else [])]))
    if not cases:
        sys.exit(f"{path} has no cases")
    return cases


def problems_of(run: Run) -> list[str]:
    """Every check this case failed, with the reason. Empty means it passed."""
    steps, tools = to_steps(run.messages), run.scenario["expect"].get("tools")
    found = [f"{check.__name__}: {p}" for check in CHECKS if check is not right_actions or tools is not None
             for p in check(steps, tools or [])]
    outcome = wrong_outcome(run)
    if run.trace_id:
        score_trajectory(run.trace_id, run.session_id, run.messages, tools)
        tracing.add_score(run.trace_id, "right_outcome", not outcome, "; ".join(outcome), run.session_id)
    return found + outcome


def run_all(cases: list[Scenario], budget: Budget, model: Any = None) -> list[tuple[Scenario, list[str], str] | None]:
    """(case, problems, what happened) for each case, or None where the budget ran out first."""
    def one(case: Scenario) -> tuple[Scenario, list[str], str] | None:
        try:
            budget.hold(CONVERSATION_MAX)
        except OutOfBudget:
            return None
        with get_usage_metadata_callback() as usage:
            try:
                run = run_scenario(case, model)
                return case, problems_of(run), run.trace()
            except Exception as e:  # one bad case must not lose the paid-for others
                return case, [f"did not finish: {type(e).__name__}: {e}"], ""
            finally:
                budget.settle(CONVERSATION_MAX, cost(simulate.count_tokens(usage.usage_metadata)))

    with ThreadPoolExecutor(simulate.WORKERS) as pool:
        return list(pool.map(one, cases))


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the agent on a dataset file. Without --budget it only checks the file, free.")
    parser.add_argument("file", type=Path, help="a .jsonl file, one case per line")
    parser.add_argument("--budget", type=float, help="run it, and the most to spend, in dollars")
    args = parser.parse_args()
    cases = read_cases(args.file)
    if args.budget is None:
        print(f"{args.file}: {len(cases)} cases, no mistakes. Nothing was run and nothing was spent.")
        if AGENT == agent.DEFAULT_MODEL:
            print(f"Running them costs about ${max(0.01, len(cases) * CONVERSATION):.2f}.")
        print("To run them, add the most you want to spend, such as --budget 0.10")
        return
    if not args.budget >= CONVERSATION_MAX:
        parser.error(f"--budget must be at least {CONVERSATION_MAX}: that much is held back for each case while it runs")
    if AGENT not in PRICES:
        parser.error(f"no price known for {AGENT}, so the budget cannot be enforced: add it to PRICES in tools/improve.py")
    keys = {"ANTHROPIC_API_KEY" if AGENT.startswith("claude") else "OPENAI_API_KEY"}
    if verifier.mode() == "claude":
        keys.add("ANTHROPIC_API_KEY")
    for key in sorted(keys):
        if not os.environ.get(key):
            parser.error(f"{key} is missing: add it to .env")

    budget = Budget(args.budget)
    results = [r for r in run_all(cases, budget) if r]
    results.sort(key=lambda r: not r[1])  # failures first
    report = [f"# {args.file.name}: {sum(not p for _, p, _ in results)} of {len(results)} passed"]
    for case, problems, happened in results:
        print(f"{'FAIL' if problems else 'pass'}  {case['id']}", *problems, sep="\n      ")
        report += ["", f"## {'FAIL' if problems else 'pass'}: {case['id']}", "", f"Right answer: {case.get('why', '')}", "",
                   *(f"- {p}" for p in problems), "", "```", happened, "```"]
    out = simulate.ROOT / "data" / "conversations" / f"{datetime.now():%Y-%m-%d-%H%M%S}-{args.file.stem}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report) + "\n")
    print(f"\n{sum(not p for _, p, _ in results)} of {len(results)} passed. ${budget.spent:.3f} spent. "
          f"{len(cases) - len(results)} not run because of the budget.")
    print(f"Read what the agent did and said in {out}")
    tracing.flush()
    sys.exit(any(p for _, p, _ in results) or len(results) < len(cases))


if __name__ == "__main__":
    main()
