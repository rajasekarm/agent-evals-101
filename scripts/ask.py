"""Send one message to the agent from the terminal.

    python scripts/ask.py --customer noah_brown_6181 "Where's my order #W7678072?"
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from customer_support_agent.agent import run_agent  # noqa: E402
from customer_support_agent.confirm import HOW_TO_CONFIRM  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--customer", required=True, help="user_id, e.g. noah_brown_6181")
parser.add_argument("--steps", action="store_true", help="also print tool calls and results")
parser.add_argument("message")
args = parser.parse_args()

message, history = args.message, []
while True:
    state = run_agent(message, customer_id=args.customer, history=history)
    if args.steps:
        print(f"Plan:\n{state['plan']}\n")
        for m in state["messages"][len(history):-1]:
            m.pretty_print()
    answer = state["messages"][-1].text
    print(answer)
    if HOW_TO_CONFIRM not in answer:
        break
    message, history = input("\nYou: "), state["messages"]
