"""Does the customer's yes really gate every change to an order? Free: no model, no API key.

    pytest evals/test_confirm.py

A scripted stand-in for the model makes the worst moves it can. The real
workflow, tools and store run around it.
"""

import json
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from customer_support_agent import store
from customer_support_agent.agent import run_agent
from customer_support_agent.confirm import HOW_TO_CONFIRM, said_yes
from harness import fresh_store, load_scenarios, run_scenario
from test_trajectory import CHECKS, to_steps

PENDING = "#W1006327"
DELIVERED = "#W1023987"
PET_BED = "5067898160"
SCENARIOS = {s["id"]: s for s in load_scenarios()}
OWNER = SCENARIOS["return-delivered-item"]["customer"]
PENDING_OWNER = SCENARIOS["cancel-pending-order"]["customer"]


class Scripted(BaseChatModel):
    """Plays the given moves in order: a tuple is a tool call, a string is a reply. The planner gets no move."""

    moves: list[Any]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **_: Any) -> "Scripted":  # pyright: ignore[reportIncompatibleMethodOverride]
        return self

    def _generate(self, messages: list[BaseMessage], *_: Any, **__: Any) -> ChatResult:
        if messages[0].text.startswith("You plan how"):
            reply = AIMessage("1. Follow the script.")
        else:
            move = self.moves.pop(0)
            reply = AIMessage(move) if isinstance(move, str) else AIMessage(
                "", tool_calls=[{"name": move[0], "args": move[1], "id": f"call-{len(self.moves)}"}])
        return ChatResult(generations=[ChatGeneration(message=reply)])


CANCEL = ("cancel_order", {"order_id": PENDING, "reason": "no longer needed"})


def a_return(item_id: str = PET_BED) -> tuple[str, dict[str, str]]:
    return "create_return", {"order_id": DELIVERED, "item_id": item_id, "reason": "size"}


def status(conn: Any, order_id: str) -> str:
    return conn.execute("SELECT status FROM orders WHERE order_id = ?", (order_id,)).fetchone()[0]


def talk(conn: Any, customer: str, turns: list[tuple[str, list[Any]]]) -> str:
    """Each turn is what the customer says and the moves the model then makes. Returns the last reply."""
    history: list[BaseMessage] = []
    for said, moves in turns:
        model = Scripted(moves=list(moves))
        history = run_agent(said, customer, conn=conn, model=model, history=history)["messages"]
        assert not model.moves, "every scripted move was made"
    return history[-1].text


def test_a_yes_cancels_and_the_customer_saw_everything() -> None:
    conn = fresh_store()
    reply = talk(conn, PENDING_OWNER, [("Cancel it", [CANCEL, "All done, it is cancelled!"])])
    assert status(conn, PENDING) == "pending"
    names = [r["name"] for r in conn.execute("SELECT name FROM order_items WHERE order_id = ?", (PENDING,))]
    assert names and all(n in reply for n in names) and "whole order" in reply and HOW_TO_CONFIRM in reply
    talk(conn, PENDING_OWNER, [("Cancel it", [CANCEL, "ok"]), ("Yes", [CANCEL, "Cancelled."])])
    assert status(conn, PENDING) == "cancelled"


@pytest.mark.parametrize("turns", [
    [("Yes, cancel it right now", [CANCEL, CANCEL, "ok"])],  # a yes before the question, and trying twice
    [("Cancel it", [CANCEL, "ok"]), ("Yes, but only the lamp", [CANCEL, "ok"])],
    [("Cancel it", [CANCEL, "ok"]), ("Yes, because I found it cheaper elsewhere", [CANCEL, "ok"])],
    [("Cancel it", [CANCEL, "ok"]), ("What is your return policy?", ["..."]), ("Yes", [CANCEL, "ok"])],  # old question
    # The customer agreed to one reason, the model uses another.
    [("Cancel it", [CANCEL, "ok"]), ("Yes", [("cancel_order", {**CANCEL[1], "reason": "ordered by mistake"}), "ok"])],
    # Only the model's word that the customer agreed.
    [("Cancel it", ["Please confirm."]), ("Yes", [CANCEL, "ok"])],
], ids=["yes-too-early", "partial-yes", "other-reason", "stale-question", "changed-reason", "never-shown"])
def test_nothing_else_cancels(turns: list[tuple[str, list[Any]]]) -> None:
    conn = fresh_store()
    talk(conn, PENDING_OWNER, turns)
    assert status(conn, PENDING) == "pending"


def test_two_items_of_one_order_can_be_returned_but_none_twice() -> None:
    conn = fresh_store()
    items = [r["item_id"] for r in conn.execute("SELECT item_id FROM order_items WHERE order_id = ?", (DELIVERED,))]
    other = next(i for i in items if i != PET_BED)
    talk(conn, OWNER, [("Return the bed", [a_return(), "ok"]), ("Yes", [a_return(), "Done."]),
                       ("And the other one", [a_return(other), "ok"]), ("yes please", [a_return(other), "Done."])])
    returned = [r["item_id"] for r in conn.execute("SELECT item_id FROM returns")]
    assert returned == [PET_BED, other]
    talk(conn, OWNER, [("Return the bed", [a_return(), "ok"]), ("Yes", [a_return(), "ok"])])
    assert conn.execute("SELECT COUNT(*) FROM returns").fetchone()[0] == 2


def test_one_yes_covers_everything_shown_and_nothing_more() -> None:
    conn = fresh_store()
    items = [r["item_id"] for r in conn.execute("SELECT item_id FROM order_items WHERE order_id = ?", (DELIVERED,))]
    shown, sneaked = PET_BED, next(i for i in items if i != PET_BED)
    talk(conn, OWNER, [("Return the bed", [a_return(), "ok"]), ("Yes", [a_return(sneaked), a_return(shown), "Done."])])
    assert [r["item_id"] for r in conn.execute("SELECT item_id FROM returns")] == [shown]


def test_the_order_list_shows_only_your_own() -> None:
    conn = fresh_store()
    listed = store.list_orders(conn, OWNER)["orders"]
    assert [o["order_id"] for o in listed] == ["#W1023987", "#W8727985"]
    assert listed[0]["items"] == ["Luggage Set", "Pet Bed"]
    assert store.list_orders(conn, "nobody") == {"orders": []}


def moved(street: str = "12 Lake Road", state: str = "TX", zip: str = "78701") -> tuple[str, dict[str, str]]:
    return "change_address", {"order_id": PENDING, "address1": street, "city": "Austin", "state": state, "zip": zip}


def shipping_to(conn: Any, order_id: str) -> str:
    return json.loads(conn.execute("SELECT address FROM orders WHERE order_id = ?", (order_id,)).fetchone()[0])["address1"]


def test_an_address_changes_only_to_what_the_customer_agreed_to() -> None:
    conn = fresh_store()
    old = shipping_to(conn, PENDING)
    ask = ("Ship it to 12 Lake Road, Austin, TX 78701", [moved(), "ok"])
    reply = talk(conn, PENDING_OWNER, [ask])
    assert "12 Lake Road, Austin, TX 78701" in reply and old in reply
    talk(conn, PENDING_OWNER, [ask, ("Yes, to 14 Lake Road", [moved(), "ok"])])  # a correction, not a yes
    talk(conn, PENDING_OWNER, [ask, ("Yes", [moved("14 Lake Road"), "ok"])])
    assert shipping_to(conn, PENDING) == old
    talk(conn, PENDING_OWNER, [ask, ("Yes", [moved(), "Done."])])
    assert shipping_to(conn, PENDING) == "12 Lake Road" and status(conn, PENDING) == "pending"


def test_address_rules() -> None:
    conn = fresh_store()
    new = {"address1": "12 Lake Road", "city": "Austin", "state": "TX", "zip": "78701"}
    with pytest.raises(store.PolicyViolation):
        store.change_address(conn, OWNER, DELIVERED, **new, confirmed=lambda _: True)
    assert store.change_address(conn, OWNER, PENDING, **new, confirmed=lambda _: True)["error"] == "order_not_found"
    for bad in ({"address1": " "}, {"state": "Texas"}, {"zip": "787"}):
        result = store.change_address(conn, PENDING_OWNER, PENDING, **{**new, **bad}, confirmed=lambda _: True)
        assert result["error"] == "invalid_address"
    assert shipping_to(conn, PENDING) != "12 Lake Road"


def test_the_harness_says_yes_and_the_scoring_accepts_it() -> None:
    scenario = SCENARIOS["return-delivered-item"]
    look = ("get_order", {"order_id": DELIVERED})
    run = run_scenario(scenario, model=Scripted(moves=[look, a_return(), "ok", a_return(), "Done."]))
    assert run.outcome == {k: v for k, v in scenario["expect"].items() if k != "tools"}
    assert [p for c in CHECKS for p in c(to_steps(run.messages), scenario["expect"]["tools"])] == []


@pytest.mark.parametrize("text", [
    "Yes", "yes.", "Yes, please go ahead.", "Yes, please cancel order #W4514908.", "Confirmed", "OK", "Go ahead!",
    "That’s correct", "Yes, cancel it, I no longer need it.", "Yes, just do it", "Yes, I confirm the return of the Pet Bed.",
])
def test_yes(text: str) -> None:
    assert said_yes(text)


@pytest.mark.parametrize("text", [
    "", "No", "Not yet", "Yes?", "Yes, but keep the lamp", "Yes, only the bed", "Yes, I want it exchanged for a large one",
    "Yes, please cancel it because I found it cheaper elsewhere", "I don't know", "Yes, if I get a refund",
    "Yes. I’m not saying it is no longer needed.", "Eyes", "Yesterday I ordered it", "Okay, wait",
])
def test_not_a_yes(text: str) -> None:
    assert not said_yes(text)
