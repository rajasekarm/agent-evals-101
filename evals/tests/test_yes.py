"""Does the real model tell a yes from a no? About one US cent for all the cases.

    pytest -v evals/tests/test_yes.py

Each case shows one or two changes and a customer's reply, labelled by hand with the changes it
agrees to. To add one, add a line to evals/datasets/yes_dataset.jsonl. What the code then does
with the judgement is tested for free in test_confirm.py.
"""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from customer_support_agent.agent import default_model
from customer_support_agent.confirm import HOW_TO_CONFIRM, agreed_to

CASES = [json.loads(line) for line in (Path(__file__).parents[1] / "datasets" / "yes_dataset.jsonl").read_text().splitlines()]
CHANGES = {  # worded as store.py words them
    "cancel": "Cancel the whole order #W1006327, 2 items: Desk Lamp (color black), $140.21; Wristwatch (strap leather), "
              "$268.77. Reason: no longer needed.",
    "return_bed": "Return 1 item from order #W1023987: Pet Bed (size medium, color grey), $210.03. The refund goes to the "
                  "original payment method, the credit card.",
    "return_luggage": "Return 1 item from order #W1023987: Luggage Set (color blue), $452.10. The refund goes to the "
                      "original payment method, the credit card.",
    "address": "Ship order #W1006327 to 12 Lake Road, Austin, TX 78701 instead of 7 Hill Street, Dallas, TX 75201.",
    "exchange": "Exchange 1 item in order #W1023987: Pet Bed, size medium for size large. $16.73 is refunded to the gift "
                "card. An order can only be exchanged once, so check that every item to swap is listed.",
}


def test_the_cases_are_well_formed() -> None:
    assert len({c["id"] for c in CASES}) == len(CASES)
    assert all(set(c["shown"]) <= CHANGES.keys() and set(c["agrees"]) <= set(range(1, len(c["shown"]) + 1)) for c in CASES)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_the_model_judges_the_yes(case: dict[str, Any]) -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is not set")
    shown = [CHANGES[s] for s in case["shown"]]
    message = "\n".join(["I can do that for you.", "", "Please confirm:", *(f"- {s}" for s in shown), "", HOW_TO_CONFIRM])
    agreed = agreed_to(default_model(), message, case["reply"], shown)
    assert [shown.index(s) + 1 for s in agreed] == case["agrees"], case["reply"]
