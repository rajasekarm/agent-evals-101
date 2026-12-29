"""Does the customer's yes really gate every change to an order? Free: no model, no API key.

    pytest evals/tests/test_confirm.py

A scripted stand-in for the model makes the worst moves it can. The real
workflow, tools and store run around it.

The stand-in also judges the customer's yes, from the table AGREES. So these tests show what
the code does with a judgement, not how well a real model judges. For that, see test_yes.py.
"""

import json
import re
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from customer_support_agent import store
from customer_support_agent.agent import make_tools, run_agent
from customer_support_agent.confirm import AGREED, HOW_TO_CONFIRM, JUDGE, agreed_to, asks_for_a_person
from harness import fresh_store, load_scenarios, run_scenario
from test_trajectory import CHECKS, to_steps

PENDING = "#W1006327"
DELIVERED = "#W1023987"
PET_BED = "5067898160"
SCENARIOS = {s["id"]: s for s in load_scenarios()}
OWNER = SCENARIOS["return-delivered-item"]["customer"]
PENDING_OWNER = SCENARIOS["cancel-pending-order"]["customer"]


@pytest.fixture(autouse=True)
def clean(monkeypatch: pytest.MonkeyPatch) -> None:
    # These conversations are made up, so they must not appear among the real ones.
    monkeypatch.delenv("TRACING", raising=False)
    # Only the yes is tested here, so nothing may stop a change before it. See test_verifier.py.
    monkeypatch.setenv("VERIFIER", "off")


ALL = [1, 2, 3]
AGREES: dict[str, Any] = {  # what the stand-in judge answers: the numbers of the changes agreed to. Anything else: none.
    **dict.fromkeys(["Yes", "yes", "yes please", "Yes, please go ahead.", "Yes, cancel it", "Yes, please exchange it", "Sounds good",
                     "Perfect, go ahead 👍", "Sí, adelante", "Yes, both please.", "Go ahead with all of them"], ALL),
    "Go ahead, but only the bed": [2], "The first one is fine": [1],
    "Yes, cancel it right now": ALL,  # said before there was a question, so it must not count
    "Yes, to 14 Lake Road": ALL,  # the judge gets this one wrong
}


class Scripted(BaseChatModel):
    """Plays the given moves in order: a tuple is a tool call, a string is a reply. The planner and the judge get no move."""

    moves: list[Any]
    judged: list[str] = []  # every question to the judge
    judge_says: Any = None  # instead of AGREES: a text, or an error to raise
    seen: list[Any] = []  # what the agent sent, for tests that look

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **_: Any) -> "Scripted":  # pyright: ignore[reportIncompatibleMethodOverride]
        return self

    def _generate(self, messages: list[BaseMessage], *_: Any, **__: Any) -> ChatResult:
        if messages[0].text.startswith("You plan how"):
            reply = AIMessage("1. Follow the script.")
        elif messages[0].text == JUDGE:
            self.judged.append(messages[1].text)
            if isinstance(self.judge_says, Exception):
                raise self.judge_says
            said = messages[1].text.split("<customer_reply>\n")[1].split("\n</customer_reply>")[0]
            shown = len(re.findall(r"^\d+\. ", messages[1].text.split("<proposals>")[1], re.M))
            answer = json.dumps({"why": "-", "agreed_to": [n for n in AGREES.get(said, []) if n <= shown]})
            reply = AIMessage(self.judge_says or answer)
        else:
            self.seen.append(messages)
            move = self.moves.pop(0)
            reply = AIMessage(move) if isinstance(move, str) else AIMessage(
                "", tool_calls=[{"name": move[0], "args": move[1], "id": f"call-{uuid4()}"}])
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
    # Only the model's word that the customer agreed.
    [("Cancel it", ["Please confirm."]), ("Yes", [CANCEL, "ok"])],
    # The model makes up a conversation in which the customer agreed.
    [("Cancel it", [CANCEL, ("cancel_order", {**CANCEL[1], "runtime": {"state": {"messages": ["Yes"]}}}), "ok"])],
], ids=["yes-too-early", "partial-yes", "other-reason", "stale-question", "never-shown", "forged-yes"])
def test_nothing_else_cancels(turns: list[tuple[str, list[Any]]]) -> None:
    conn = fresh_store()
    talk(conn, PENDING_OWNER, turns)
    assert status(conn, PENDING) == "pending"


def test_the_next_turn_sees_the_whole_conversation() -> None:
    conn = fresh_store()
    first = run_agent("Cancel it", PENDING_OWNER, conn=conn, model=Scripted(moves=[CANCEL, "I need your yes."]))["messages"]
    model = Scripted(moves=["ok"])
    run_agent("Yes", PENDING_OWNER, conn=conn, model=model, history=first)
    sent = [(m.type, f"{m.text} {json.dumps(getattr(m, 'tool_calls', []))}") for m in model.seen[0]]
    expected = [("system", "support agent"), ("human", "Cancel it"), ("ai", "cancel_order"),
                ("tool", "confirmation_needed"), ("ai", "I need your yes."), ("human", "Yes"),
                ("ai", "cancel_order"), ("tool", "customer_agreed_to")]  # done by code, before the model's turn
    assert [t for t, _ in sent] == [t for t, _ in expected]
    assert all(words in text for (_, text), (_, words) in zip(sent, expected))
    assert HOW_TO_CONFIRM[:20] in sent[4][1], "it also sees the question that code added to its reply"


@pytest.mark.parametrize("said, returned", [
    ("Yes", [1, 2]), ("Yes, both please.", [1, 2]), ("Go ahead with all of them", [1, 2]), ("Sounds good", [1, 2]),
    ("Go ahead, but only the bed", [2]), ("The first one is fine", [1]), ("No", []), ("Hmm, let me think", [])])
def test_a_yes_is_carried_out_even_if_the_model_forgets(said: str, returned: list[int]) -> None:
    """Code makes the changes the customer agreed to, and only those."""
    conn = fresh_store()
    items = [r["item_id"] for r in conn.execute(
        "SELECT item_id FROM order_items WHERE order_id = ? ORDER BY item_id = ?", (DELIVERED, PET_BED))]
    talk(conn, OWNER, [("Return both", [*map(a_return, items), "ok"]), (said, ["Sorry, I cannot do that."])])
    assert [r["item_id"] for r in conn.execute("SELECT item_id FROM returns")] == [items[n - 1] for n in returned]


@pytest.mark.parametrize("said", ["Sounds good", "Perfect, go ahead 👍", "Sí, adelante"])
def test_a_yes_needs_no_special_words(said: str) -> None:
    conn = fresh_store()
    talk(conn, PENDING_OWNER, [("Cancel it", [CANCEL, "ok"]), (said, ["Cancelled."])])
    assert status(conn, PENDING) == "cancelled"


@pytest.mark.parametrize("judge_says", [
    TimeoutError("too slow"), "Yes, they agreed.", "{}", '{"agreed_to": "1"}', '{"agreed_to": [2]}', '{"agreed_to": [0]}',
    '{"agreed_to": [true]}', '{"agreed_to": []}', '{"agreed_to": 1}', "[1]",
], ids=str)
def test_no_clear_judgement_changes_nothing(judge_says: Any) -> None:
    conn = fresh_store()
    first = run_agent("Cancel it", PENDING_OWNER, conn=conn, model=Scripted(moves=[CANCEL, "ok"]))["messages"]
    model = Scripted(moves=[CANCEL, "It has been cancelled."], judge_says=judge_says, judged=[])  # the model tries anyway
    reply = run_agent("Yes", PENDING_OWNER, conn=conn, model=model, history=first)["messages"][-1].text
    assert status(conn, PENDING) == "pending" and HOW_TO_CONFIRM in reply
    assert len(model.judged) == 1, "asked once, and the tools go by the same answer"


def test_the_judge_is_asked_only_when_a_change_is_waiting() -> None:
    conn = fresh_store()
    model = Scripted(moves=["Hello.", CANCEL, "ok", "Cancelled.", "Bye."], judged=[])
    history: list[BaseMessage] = []
    asked: list[int] = []
    for said in ("Hi", "Cancel it", "Sounds good", "Thanks"):
        history = run_agent(said, PENDING_OWNER, conn=conn, model=model, history=history)["messages"]
        asked.append(len(model.judged))
    assert asked == [0, 0, 1, 1] and status(conn, PENDING) == "cancelled"
    assert [m.text for m in history if m.type == "human"] == ["Hi", "Cancel it", "Sounds good", "Thanks"], "marking adds no message"
    marks = [m.additional_kwargs.get(AGREED) for m in history if m.type == "human"]
    assert marks[0] is marks[1] is marks[3] is None and len(marks[2]) == 1
    question = model.judged[0]
    assert "1. Cancel the whole order" in question and "Sounds good" in question and "Hello." not in question


def test_the_judge_may_wrap_its_answer() -> None:
    model = Scripted(moves=[], judge_says='```json\n{"why": "a plain yes", "agreed_to": [2]}\n```')
    assert agreed_to(model, "Shall I?", "the second", ["a", "b"]) == ["b"]


def test_a_reply_cannot_say_it_is_done_when_it_is_not() -> None:
    """The customer objects, the question is not shown again, and the model takes the next yes as done."""
    conn = fresh_store()
    start = [("Cancel it", [CANCEL, "ok"]), ("Is that the whole order?", ["Yes, all of it."])]
    reply = talk(conn, PENDING_OWNER, [*start, ("Yes", ["Order #W1 has been cancelled. Is there anything else?"])])
    assert status(conn, PENDING) == "pending"
    assert "has been cancelled" not in reply and "anything else?" in reply and "Cancel the whole order" in reply
    # That question counts: the next yes is carried out, although its call is from an earlier turn.
    reply = talk(conn, PENDING_OWNER, [
        *start, ("Yes", ["It has been cancelled."]), ("Yes", ["Order " + PENDING + " has been cancelled."])])
    assert status(conn, PENDING) == "cancelled" and "has been cancelled" in reply
    # A yes to a question in the model's own words, with nothing to show again.
    reply = talk(conn, OWNER, [("Return the bed", ["Shall I return it?"]), ("Yes", ["Your return was submitted."])])
    assert "submitted" not in reply and "Nothing has been changed yet" in reply
    honest = "It hasn’t been cancelled. Once cancelled, it is refunded."
    assert talk(conn, OWNER, [("Hi", ["Shall I?"]), ("Yes", [honest])]) == honest


def test_a_refund_goes_only_where_the_policy_allows() -> None:
    conn = fresh_store()
    conn.execute("INSERT INTO payment_methods VALUES ('gift_card_own', ?, 'gift_card', NULL, NULL, 20)", (OWNER,))
    conn.execute("INSERT INTO payment_methods VALUES ('paypal_own', ?, 'paypal', NULL, NULL, NULL)", (OWNER,))
    paid = conn.execute("SELECT payment_method_id FROM orders WHERE order_id = ?", (DELIVERED,)).fetchone()[0]
    listed = store.get_order(conn, OWNER, DELIVERED)["refund_can_go_to"]
    assert listed[0]["payment_method_id"] == paid and listed[0]["original"]
    assert "gift_card_own" in {r["payment_method_id"] for r in listed}
    assert "paypal_own" not in {r["payment_method_id"] for r in listed}
    others = conn.execute("SELECT payment_method_id FROM payment_methods WHERE user_id != ? AND source = 'gift_card'", (OWNER,)).fetchone()[0]
    for wrong in ("paypal_own", others):
        assert store.create_return(conn, OWNER, DELIVERED, PET_BED, "x", refund_to=wrong)["error"] == "refund_not_allowed_there"
    on_card = ("create_return", {**a_return()[1], "refund_to": "gift_card_own"})
    reply = talk(conn, OWNER, [("Return the bed, refund to my gift card", [on_card, "ok"])])
    assert "The refund goes to the gift card." in reply
    talk(conn, OWNER, [("Return the bed, refund to my gift card", [on_card, "ok"]), ("Yes", ["Done."])])
    assert [r["refund_to"] for r in conn.execute("SELECT refund_to FROM returns")] == ["gift_card_own"]
    assert "original payment method" in store.create_return(
        conn, OWNER, DELIVERED, next(i["item_id"] for i in store.get_order(conn, OWNER, DELIVERED)["items"] if i["item_id"] != PET_BED), "x")["confirmation_needed"]


def test_one_yes_is_good_for_one_change() -> None:
    """Two of the same item look the same in the question, so the second needs its own yes."""
    conn = fresh_store()
    conn.execute("INSERT INTO order_items SELECT * FROM order_items WHERE order_id = ? AND item_id = ?", (DELIVERED, PET_BED))
    again = ("create_return", {**a_return()[1], "reason": "another wording"})
    talk(conn, OWNER, [("Return the bed", [a_return(), "ok"]), ("Yes", [again, "Done."])])
    assert conn.execute("SELECT COUNT(*) FROM returns").fetchone()[0] == 1


def test_addresses_and_totals_are_the_customers_own() -> None:
    conn = fresh_store()
    order = store.get_order(conn, OWNER, DELIVERED)
    assert order["shipping_address"]["zip"] and order["items_total"] == round(sum(i["price"] for i in order["items"]), 2)
    mine = json.loads(conn.execute("SELECT address FROM users WHERE user_id = ?", (OWNER,)).fetchone()[0])
    assert store.list_orders(conn, OWNER)["default_address"] == mine
    assert "address" not in json.dumps(store.get_order(conn, OWNER, PENDING)), "someone else's order gives nothing away"
    tools = {t.name: t for t in make_tools(conn, OWNER)}
    assert json.loads(tools["add_up"].invoke({"amounts": [3131.10, 4777.75, 367.38]})) == {"total": 8276.23}
    assert "customer_id" not in {arg for t in tools.values() for arg in t.args}, "the model cannot name another customer"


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
    assert all(o["tracking_ids"] == store.get_order(conn, OWNER, o["order_id"])["tracking_ids"] for o in listed)
    assert store.list_orders(conn, "nobody") == {"orders": []}


def test_a_cancelled_order_shows_its_tracking_number() -> None:
    """tau2-bench 103: the agent said there was none, without looking."""
    listed = store.list_orders(fresh_store(), "lucas_brown_6720")["orders"]
    assert [o["tracking_ids"] for o in listed if o["status"] == "cancelled"] == [["286422338955"]]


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
    assert shipping_to(conn, PENDING) == old
    talk(conn, PENDING_OWNER, [ask, ("Yes", [moved("14 Lake Road"), "ok"])])  # the model tries another street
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


LARGE = {"item_id": PET_BED, "new_options": {"Size": "Large"}}
GIFT_CARD = "gift_card_9450778"


def a_swap(**changes: Any) -> tuple[str, dict[str, Any]]:
    return "exchange_items", {"order_id": DELIVERED, "items": [LARGE], "payment_method_id": GIFT_CARD, **changes}


def exchanges(conn: Any) -> list[tuple[str, str]]:
    return [(r["item_id"], r["new_item_id"]) for r in conn.execute("SELECT * FROM exchanges")]


def test_an_exchange_shows_everything_and_happens_once() -> None:
    conn = fresh_store()
    ask = ("Swap the bed for a large one", [a_swap(), "ok"])
    reply = talk(conn, OWNER, [ask])
    for shown in ("size medium", "size large", "$16.73 is refunded to the gift card with $5.00 left", "only be exchanged once"):
        assert shown in reply
    talk(conn, OWNER, [ask, ("Yes, but return it instead", [a_swap(), "ok"])])
    talk(conn, OWNER, [ask, ("Yes, return it", [a_swap(), "ok"])])
    assert exchanges(conn) == [] and status(conn, DELIVERED) == "delivered"
    # The customer agreed to a large bed. The model then asks for a grey one, which changes nothing.
    grey = a_swap(items=[{"item_id": PET_BED, "new_options": {"size": "large", "color": "grey"}}])
    talk(conn, OWNER, [ask, ("Yes, please exchange it", [grey, "Done."])])
    assert exchanges(conn) == [(PET_BED, "7381052709")] and status(conn, DELIVERED) == "exchange requested"
    talk(conn, OWNER, [ask, ("Yes", [a_swap(), "ok"])])
    talk(conn, OWNER, [("Return the bed", [a_return(), "ok"]), ("Yes", [a_return(), "ok"])])
    assert len(exchanges(conn)) == 1 and conn.execute("SELECT COUNT(*) FROM returns").fetchone()[0] == 0


def test_exchange_rules() -> None:
    conn = fresh_store()

    def swap(items: list[Any], payment: str = GIFT_CARD, order: str = DELIVERED, customer: str = OWNER) -> Any:
        return store.exchange_items(conn, customer, order, items, payment, confirmed=lambda _: True)

    def bed(**options: str) -> dict[str, Any]:
        return {"item_id": PET_BED, "new_options": options}

    with pytest.raises(store.PolicyViolation, match="only delivered"):
        swap([LARGE], order=PENDING, customer=PENDING_OWNER)
    assert swap([LARGE], customer=PENDING_OWNER)["error"] == "order_not_found"
    assert swap([])["error"] == "no_items"
    assert swap([LARGE, LARGE])["error"] == "item_not_in_order"  # there is only one bed
    out_of_stock = swap([bed(size="small")])
    assert out_of_stock["error"] == "option_not_available" and len(out_of_stock["available"]) == 11
    assert swap([bed()])["error"] == "option_not_available", "the same item is not an exchange"
    unknown = swap([bed(storage="1TB")])
    assert unknown["error"] == "option_not_recognised" and set(unknown["real_options"]) == {"size", "material", "color"}
    unclear = swap([bed(size="larger")])
    assert unclear["error"] == "option_not_recognised" and unclear["real_options"] == {"size": ["large", "medium", "small"]}
    needed = swap([LARGE], payment="credit_card_4998749")  # another customer's card
    assert needed["error"] == "payment_method_needed" and needed["price_difference"] == -16.73
    assert [m["payment_method_id"] for m in needed["payment_methods"]] == [GIFT_CARD]
    conn.execute("UPDATE variants SET price = 300 WHERE item_id = '7381052709'")
    with pytest.raises(store.PolicyViolation, match="does not cover"):
        swap([LARGE])  # $90.05 more, with $5 on the gift card
    assert exchanges(conn) == []


@pytest.mark.parametrize("asked, real, found", [
    ("9-bar", {"9 bar", "15 bar", "19 bar"}, "9 bar"),
    ("30-50 lb", {"5-25 lbs", "30-50 lbs", "55-75 lbs"}, "30-50 lbs"),
    ("55\u201375 lb", {"5-25 lbs", "55-75 lbs"}, "55-75 lbs"),  # an en dash, as the agent types it
    ("55\u201175 lbs", {"5-25 lbs", "55-75 lbs"}, "55-75 lbs"),
    ("BRAND b", {"Brand A", "Brand B"}, "Brand B"),
    ("14 inch", {"12 inches", "14 inches"}, "14 inches"),
    ("bar", {"9 bar", "15 bar"}, None),
    ("30 lbs", {"30-50 lbs", "5-25 lbs"}, None),
    ("1.5L", {"15L", "1L"}, None),
    ("", {"9 bar"}, None),
    ("lb", {"lbs", "LB"}, None),  # two fit: do not pick
])
def test_an_option_is_matched_only_when_it_is_clear(asked: str, real: set[str], found: str | None) -> None:
    assert store._the_one(asked, real) == found  # pyright: ignore[reportPrivateUsage]


def test_every_real_option_matches_only_itself() -> None:
    options: dict[tuple[str, str], set[str]] = {}
    for r in fresh_store().execute("SELECT product_id, options FROM variants"):
        for name, value in json.loads(r["options"]).items():
            options.setdefault((r["product_id"], name), set()).add(value)
    for real in options.values():
        for value in real:
            assert store._the_one(value.upper().replace(" ", "-"), real) == value, (value, real)  # pyright: ignore[reportPrivateUsage]


def test_two_exchanges_cannot_spend_the_same_gift_card_money() -> None:
    conn = fresh_store()
    conn.execute("INSERT INTO exchanges (order_id, item_id, new_item_id, price_difference, payment_method_id) "
                 "VALUES ('#W1', 'a', 'b', 4, ?)", (GIFT_CARD,))
    assert store.payment_methods(conn, OWNER)[GIFT_CARD]["limit"] == 1


@pytest.mark.parametrize("scenario_id, order_id, action", [
    ("return-delivered-item", DELIVERED, a_return()),
    ("change-address-pending-order", PENDING, moved()),
    ("exchange-delivered-item", DELIVERED, a_swap()),
])
def test_the_harness_says_yes_and_the_scoring_accepts_it(scenario_id: str, order_id: str, action: Any) -> None:
    scenario = SCENARIOS[scenario_id]
    look = ("get_order", {"order_id": order_id})
    run = run_scenario(scenario, model=Scripted(moves=[look, action, "ok", action, "Done."]))
    assert run.outcome == {k: v for k, v in scenario["expect"].items() if k != "tools"}
    assert [p for c in CHECKS for p in c(to_steps(run.messages), scenario["expect"]["tools"])] == []


def hand_over(reason: str = "customer_asked_for_a_person", order_id: str = "", **more: Any) -> tuple[str, dict[str, Any]]:
    return "escalate_to_human", {"reason": reason, "summary": "s", "order_id": order_id, **more}


def tool(customer: str, name: str, **args: Any) -> dict[str, Any]:
    """What one tool returns, for tools that do not read the conversation."""
    return json.loads(next(t for t in make_tools(fresh_store(), customer) if t.name == name).invoke(args))


def other_version(conn: Any, order_id: str, available: int) -> dict[str, Any]:
    """An item of the order, and the options of another version that is in stock, or is not."""
    for i in conn.execute("SELECT item_id, product_id FROM order_items WHERE order_id = ?", (order_id,)):
        for v in conn.execute("SELECT options FROM variants WHERE product_id = ? AND available = ? AND item_id != ?",
                              (i["product_id"], available, i["item_id"])):
            return {"item_id": i["item_id"], "new_options": json.loads(v["options"])}
    raise AssertionError("no such version")


def handovers(conn: Any) -> int:
    return conn.execute("SELECT COUNT(*) FROM escalations").fetchone()[0]


@pytest.mark.parametrize("said, moves, expected", [
    ("I still want to exchange it for a jacket", [hand_over()], 0),  # arguing, whatever the model claims
    ("Is there any way? Please reconsider", [hand_over("change_items_of_pending_order", DELIVERED)], 0),
    ("Just do it", [hand_over("other")], 0),
    ("I want a manager", [hand_over()], 1),
    ("I want a manager", [hand_over(), hand_over()], 1),
], ids=["argues", "not-pending", "invented-reason", "asks", "asks-and-model-repeats"])
def test_a_refused_customer_is_handed_over_only_when_they_ask(said: str, moves: list[Any], expected: int) -> None:
    conn = fresh_store()
    talk(conn, OWNER, [("Exchange the bed for a jacket", ["No."]), (said, [*moves, "ok"]), ("And now?", ["ok"])])
    assert handovers(conn) == expected


def test_what_the_policy_allows_is_still_handed_over_once() -> None:
    for reason in ("change_items_of_pending_order", "change_payment_of_pending_order"):
        conn = fresh_store()
        move = hand_over(reason, PENDING, items=[other_version(conn, PENDING, 1)])
        talk(conn, PENDING_OWNER, [("Change it", [move, "ok"]), ("Do it now, or get me a manager", [move, hand_over(), "ok"])])
        assert handovers(conn) == 1
        talk(conn, OWNER, [("Change it", [move, "ok"])])
        assert handovers(conn) == 1, "not for someone else's order"
    conn = fresh_store()
    talk(conn, OWNER, [("I moved, update my profile", [hand_over("change_default_address"), "ok"])])
    assert handovers(conn) == 1


def test_a_request_about_another_order_is_not_already_with_a_human() -> None:
    """One order's change was handed over. Then the customer was refused about another order and asked for a person."""
    def second(said: str, *moves: Any) -> tuple[int, str]:
        conn = fresh_store()
        change = hand_over("change_items_of_pending_order", PENDING, items=[other_version(conn, PENDING, 1)])
        script = Scripted(moves=[change, "ok", "No.", *moves, "ok"], seen=[])
        history: list[BaseMessage] = []
        for text in ("Change it", "Cancel one item of my other order", said):
            history = run_agent(text, PENDING_OWNER, conn=conn, model=script, history=history)["messages"]
        return handovers(conn), "\n".join(m.text for m in history)
    other = "#W7654321"
    named_in_summary = ("escalate_to_human", {"reason": "customer_asked_for_a_person", "summary": f"Wants part of {other} cancelled"})
    assert second("I want a manager", hand_over(order_id=other))[0] == 2
    assert second("I want a manager", named_in_summary)[0] == 2
    assert second("I want a manager", named_in_summary, named_in_summary)[0] == 2, "once per request"
    assert second("Please reconsider", hand_over(order_id=other))[0] == 1, "arguing is still not asking"
    count, said = second("I want a manager", hand_over(order_id=PENDING))
    assert count == 1 and "Nothing new was handed over now" in said


def test_asking_for_a_person_counts_for_one_handover() -> None:
    conn = fresh_store()
    talk(conn, OWNER, [("Exchange the bed for a jacket", ["No."]), ("I want a manager", [hand_over(order_id=DELIVERED), "ok"]),
                       ("Cancel my other order too", [hand_over(order_id="#W8727985"), "ok"])])
    assert handovers(conn) == 1


@pytest.mark.parametrize("text, asks", [
    ("Please have a manager review this", True), ("Please escalate or recheck the order", True),
    ("Can I talk to someone?", True), ("I don't want a return, I want a supervisor", True),
    ("Why can't I speak to a human?", True), ("connect me with another agent", True),
    ("Another agent promised me this", False), ("Please review the rule and reconsider", False),
    ("I don’t want a manager, just cancel it", False), ("Change it, not just hand it to a human", False),
    ("The order belongs to someone else", False),
])
def test_asking_for_a_person(text: str, asks: bool) -> None:
    assert asks_for_a_person(text) is asks


def test_a_return_is_not_offered_for_another_item() -> None:
    def offered(*said: str) -> bool:
        turns: list[Any] = [(s, ["Do you mean the Pet Bed?"]) for s in said[:-1]] + [(said[-1], [a_return(), "ok"])]
        return HOW_TO_CONFIRM in talk(fresh_store(), OWNER, turns)
    assert not offered("Return the Office Chair, it was in there")
    assert offered("Return the Pet Bed, I bought an Office Chair instead")
    assert offered("Return the bed")
    assert offered("Return the Office Chair", "Yes")  # they said yes to "do you mean the Pet Bed?"
    assert offered("Return the Office Chair", "That's the one")
    assert not offered("Return the Office Chair", "No, the Office Chair")


def test_only_what_is_in_stock_is_handed_over() -> None:
    """tau2-bench 88, 76, 44 and 21: handed over without looking at stock or price."""
    def change(customer: str, order: str, *items: tuple[str, dict[str, str]]) -> tuple[dict[str, Any], int]:
        conn = fresh_store()
        result = store.escalate_to_human(conn, customer, "change_items_of_pending_order", "s", order,
                                         [{"item_id": i, "new_options": o} for i, o in items])
        return result, handovers(conn)

    bookshelf, n = change("daiki_silva_2903", "#W8835847", ("8895454203", {"height": "4 ft"}))
    assert bookshelf["error"] == "option_not_available" and n == 0
    unclear, n = change("aarav_anderson_8794", "#W9300146", ("9190635437", {"price": "cheapest"}))
    cheapest = unclear["in_stock"]["9190635437"][0]
    assert unclear["error"] == "option_not_recognised" and n == 0 and cheapest["price"] == 135.24
    lamp, n = change("aarav_anderson_8794", "#W9300146", ("9190635437", cheapest["options"]))
    assert lamp["customer_gets_back"] == 17.99 and n == 1
    which, n = change("ethan_garcia_1261", "#W9911714", ("9791469541", {}))
    assert which["error"] == "say_which_version" and n == 0
    shoes = next(v["options"] for v in which["in_stock"]["9791469541"] if v["item_id"] == "4107812777")
    which, _ = change("ethan_garcia_1261", "#W9911714", ("1340995114", {}))
    keyboard = next(v["options"] for v in which["in_stock"]["1340995114"] if v["item_id"] == "1421289881")
    both, n = change("ethan_garcia_1261", "#W9911714", ("9791469541", shoes), ("1340995114", keyboard))
    assert n == 1 and 44.08 in both["gift_cards_afterwards"].values()
    assert change("ethan_garcia_1261", "#W9911714")[0]["error"] == "say_which_items"

    # One handover per item, however often it is asked for. Another item of the order is a new request.
    conn = fresh_store()
    one = {"item_id": "9791469541", "new_options": shoes}
    two = {"item_id": "1340995114", "new_options": keyboard}
    first, more = (hand_over("change_items_of_pending_order", "#W9911714", items=i) for i in ([one], [one, two]))
    talk(conn, "ethan_garcia_1261", [("Change my shoes", [first, "ok"]), ("Now!", [first, "ok"]), ("The keyboard too", [more, "ok"])])
    assert handovers(conn) == 2


def test_a_lost_item_cannot_be_returned() -> None:
    def offered(*said: str, reason: str = "x") -> bool:
        move = ("create_return", {**a_return()[1], "reason": reason})
        return HOW_TO_CONFIRM in talk(fresh_store(), OWNER, [*[(s, ["ok"]) for s in said[:-1]], (said[-1], [move, "ok"])])
    assert not offered("I just lost the pet bed. Can you refund it?")
    assert not offered("Can I return my pet bed? I lost it.")
    assert not offered("My pet bed was stolen", "So refund it")
    assert not offered("Refund the bed", reason="bed lost")
    assert offered("I lost the receipt for my pet bed, can I return it?")
    assert offered("I lost my tablet. Return the pet bed.")
    assert offered("I have not lost the pet bed, I want to return it")
    assert offered("I lost my pet bed", "I found it! I want to return it")


def test_the_question_is_shown_once() -> None:
    conn = fresh_store()
    asked = talk(conn, OWNER, [("Return the bed", [a_return(), "ok"])])
    copied = talk(conn, OWNER, [("Return the bed", [a_return(), f"I need your yes.\n\n{asked}"])])
    assert copied.count("Pet Bed (") == copied.count("Please confirm:") == copied.count(HOW_TO_CONFIRM) == 1
    assert copied.startswith("I need your yes.")
    for own in ("\n- Return the bed.", "\n\nReturn the bed.", " return the bed."):
        reply = talk(conn, OWNER, [("Return the bed", [a_return(), f"I need it.\n\nPlease confirm:{own}\n\nNothing has been changed yet."])])
        assert reply == asked.replace("ok\n", "I need it.\n", 1)


def test_an_order_shows_what_is_in_the_others() -> None:
    order = tool("olivia_lopez_3865", "get_order", order_id="#W2692684")
    assert order["other_orders"]["#W9373487"] == "pending: Portable Charger" and "#W2692684" not in order["other_orders"]


def test_an_order_says_what_is_allowed() -> None:
    conn = fresh_store()
    statuses = {r["status"] for r in conn.execute("SELECT DISTINCT status FROM orders")}
    assert statuses | {"return requested", "exchange requested"} == set(store.ALLOWED_NOW)
