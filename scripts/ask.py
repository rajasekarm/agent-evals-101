"""Send one message to the agent from the terminal.

    python scripts/ask.py --customer noah_brown_6181 "Where's my order #W7678072?"
"""

import argparse
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "evals" / "tools"), str(ROOT / "evals" / "tests")]

from customer_support_agent.agent import run_agent  # noqa: E402
from customer_support_agent.confirm import HOW_TO_CONFIRM  # noqa: E402
from test_trajectory import score_trajectory  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--customer", required=True, help="user_id, e.g. noah_brown_6181")
parser.add_argument("--steps", action="store_true", help="also print tool calls and results")
parser.add_argument("message")
args = parser.parse_args()

message, history, session_id, first_trace = args.message, [], str(uuid4()), None
while True:
    state = run_agent(message, customer_id=args.customer, history=history, session_id=session_id)
    first_trace = first_trace or state["trace_id"]
    if args.steps:
        print(f"Plan:\n{state['plan']}\n")
        for m in state["messages"][len(history):-1]:
            m.pretty_print()
    answer = state["messages"][-1].text
    print(answer)
    if HOW_TO_CONFIRM not in answer:
        break
    message, history = input("\nYou: "), state["messages"]

if first_trace:  # recorded, so score the path. Nobody said which actions are right here, so that check is left out
    score_trajectory(first_trace, session_id, state["messages"], None)
