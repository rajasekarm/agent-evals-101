"""The verifier (verifier.py): it questions a change the customer did not ask for, and lets the others through.

No model is called: these are free. The conversations are shortened from saved tau2-bench practice cases.
"""

import json
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from customer_support_agent import claude_check, verifier
from customer_support_agent.confirm import HOW_TO_CONFIRM
from harness import fresh_store, load_scenarios
from test_confirm import CANCEL, PENDING, PENDING_OWNER, status, talk

STORE = fresh_store()  # only read
LAPTOPS, TABLETS, VACUUM, CARDS = "lei_wilson_4541", "chen_silva_7485", "daiki_johnson_9523", "sofia_li_9219"


def swap(order: str, item: str, pay: str = "", **options: str) -> tuple[str, dict[str, Any]]:
    return "exchange_items", {"order_id": order, "items": [{"item_id": item, "new_options": options}], "payment_method_id": pay}


def back(order: str, item: str) -> tuple[str, dict[str, Any]]:
    return "create_return", {"order_id": order, "item_id": item, "reason": "x", "refund_to": ""}


LAPTOP = swap("#W2905754", "3478699712", processor="i7")
CHEAP_TABLET, DEAR_TABLET = back("#W3069600", "8551474201"), back("#W9571698", "6065192424")
ROBOT_VACUUM = back("#W9502127", "6259501109")
CAMERA_MASTERCARD = swap("#W4689314", "5996159312", "credit_card_8105988", resolution="20MP")


def cancel(reason: str) -> tuple[str, dict[str, Any]]:
    return "cancel_order", {"order_id": "#W1", "reason": reason}


def check(customer: str, call: tuple[str, dict[str, Any]], *said: str | BaseMessage) -> str | None:
    messages = [HumanMessage(s) if isinstance(s, str) else s for s in said]
    found = verifier.objection(STORE, customer, messages, *call, "the change")
    return found["check"] if found else None


@pytest.mark.parametrize(("expected", "customer", "call", "said"), [
    # The reason for a cancellation must be the customer's own.
    ("cancel_reason", "x", cancel("ordered by mistake"), ["Cancel my order, I don't like it anymore."]),
    ("cancel_reason", "x", cancel("no longer needed"), ["Cancel it, I found it cheaper elsewhere."]),
    ("cancel_reason", "x", cancel("no longer needed"), ["Please cancel the boot."]),
    (None, "x", cancel("no longer needed"), ["Cancel it.", "I don’t need it any more."]),
    (None, "x", cancel("no longer needed"), ["My plans changed and I won't be able to use it."]),
    (None, "x", cancel("ordered by mistake"), ["I ordered this by accident."]),
    # Two laptops in two orders.
    ("which_item", LAPTOPS, LAPTOP, ["I want to exchange my laptop for the i7 version."]),
    (None, LAPTOPS, LAPTOP, ["I want to exchange my laptop for the i7 version.", "The one with 16GB."]),
    (None, LAPTOPS, LAPTOP, ["Exchange the laptop in order #W2905754 for the i7 version."]),
    (None, LAPTOPS, LAPTOP, ["Exchange the laptop that came with the garden hose."]),
    (None, LAPTOPS, LAPTOP, ["Exchange both of my laptops for the i7 version."]),
    (None, LAPTOPS, LAPTOP, ["Exchange my laptop.", AIMessage("The one in #W2905754 or in #W4073673?"), "The first."]),
    # "The more expensive one" is a fact that code can look up.
    ("which_item", TABLETS, CHEAP_TABLET, ["I got two tablets. Return the more expensive one."]),
    (None, TABLETS, DEAR_TABLET, ["I got two tablets. Return the more expensive one."]),
    (None, TABLETS, DEAR_TABLET, ["Return the less expensive tablet.", "No, the more expensive tablet instead."]),
    # Another version of the same product is an exchange.
    ("exchange_instead", VACUUM, ROBOT_VACUUM, ["Exchange the robotic vacuum cleaner for a canister one.", "Then return it."]),
    (None, VACUUM, ROBOT_VACUUM, ["Return the robotic vacuum cleaner."]),
    # The card they asked for.
    ("payment_method", CARDS, CAMERA_MASTERCARD, ["Exchange my camera for 20MP. Use my Visa."]),
    (None, CARDS, CAMERA_MASTERCARD, ["Exchange my camera for 20MP. Use my Visa.", "OK, the Mastercard then."]),
    (None, CARDS, CAMERA_MASTERCARD, ["Exchange my camera for 20MP."]),
])
def test_objections(expected: str | None, customer: str, call: tuple[str, dict[str, Any]], said: list[Any]) -> None:
    assert check(customer, call, *said) == expected


def test_it_asks_once_except_for_the_cancellation_reason() -> None:
    def asked(customer: str, call: tuple[str, dict[str, Any]], first: str) -> list[BaseMessage]:
        found = verifier.objection(STORE, customer, [HumanMessage(first)], *call, "the change")
        return [HumanMessage(first), AIMessage("", tool_calls=[{"name": call[0], "args": call[1], "id": "1"}]),
                ToolMessage(json.dumps(found), tool_call_id="1")]

    before = asked(LAPTOPS, LAPTOP, "Exchange my laptop.")
    assert check(LAPTOPS, LAPTOP, *before) == "which_item", "trying again at once does not help"
    assert check(LAPTOPS, LAPTOP, *before, AIMessage("Which one?"), "The space grey one.") is None
    before = asked("x", cancel("no longer needed"), "Cancel it.")
    assert check("x", cancel("no longer needed"), *before, AIMessage("Why?"), "It is cheaper elsewhere.") == "cancel_reason"


def test_in_a_conversation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRACING", raising=False)
    monkeypatch.delenv("VERIFIER", raising=False)
    conn = fresh_store()
    first = [("Cancel it", [CANCEL, "Why do you want to cancel?"])]
    assert HOW_TO_CONFIRM not in talk(conn, PENDING_OWNER, first), "the customer is not asked to agree to a made-up reason"
    second = [*first, ("I don't need it any more", [CANCEL, "ok"])]
    assert HOW_TO_CONFIRM in talk(conn, PENDING_OWNER, second) and status(conn, PENDING) == "pending"
    talk(conn, PENDING_OWNER, [*second, ("Yes", ["Cancelled."])])
    assert status(conn, PENDING) == "cancelled"

    monkeypatch.setenv("VERIFIER", "off")
    assert HOW_TO_CONFIRM in talk(fresh_store(), PENDING_OWNER, first)


def test_the_eval_scenarios_are_not_stopped() -> None:
    """Every scenario that should end in a cancellation says why."""
    for s in load_scenarios():
        if "cancel_order" in s["expect"].get("tools", []):
            reasons = ("no longer needed", "ordered by mistake")
            assert None in [check(s["customer"], cancel(r), s["message"]) for r in reasons], s["id"]


class FakeClaude:
    """Stands in for the Anthropic client: gives these answers in turn, and keeps what it was sent."""

    def __init__(self, *answers: claude_check.Verdict | Exception | None):
        self.answers, self.sent, self.messages = list(answers), list[dict[str, Any]](), self

    def parse(self, **request: Any) -> Any:
        self.sent.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(parsed_output=answer, stop_reason="end_turn" if answer else "refusal",
                               usage=SimpleNamespace(input_tokens=100, output_tokens=10))


FINE = claude_check.Verdict(matches=True, problem="")
WRONG = claude_check.Verdict(matches=False, problem="They want the order kept.")


@pytest.fixture
def claude(monkeypatch: pytest.MonkeyPatch) -> Any:
    def use(*answers: claude_check.Verdict | Exception | None) -> FakeClaude:
        fake = FakeClaude(*answers)
        monkeypatch.setattr(claude_check, "_client", lambda: fake)
        return fake

    monkeypatch.setenv("VERIFIER", "claude")
    monkeypatch.delenv("TRACING", raising=False)
    return use


def test_claude_in_a_conversation(claude: Any) -> None:
    conn, fake = fresh_store(), claude(WRONG)
    first = [("I don't need it any more", [CANCEL, CANCEL, "Do you want to keep it?"])]
    with get_usage_metadata_callback() as usage:
        assert HOW_TO_CONFIRM not in talk(conn, PENDING_OWNER, first)
    assert len(fake.sent) == 1, "the same change is not paid for twice in one turn"
    assert "CUSTOMER: I don't need it any more" in fake.sent[0]["messages"][0]["content"]
    assert usage.usage_metadata[claude_check.MODEL]["input_tokens"] == 100, "Claude counts towards the budget"

    fake = claude(WRONG)
    second = [*first, ("No, cancel it", [CANCEL, "ok"])]
    assert HOW_TO_CONFIRM in talk(conn, PENDING_OWNER, second) and len(fake.sent) == 1, "it asks once"
    claude(WRONG)
    talk(conn, PENDING_OWNER, [*second, ("Yes", ["Cancelled."])])
    assert status(conn, PENDING) == "cancelled"


def test_claude_is_only_asked_when_the_rules_find_nothing(claude: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = claude(FINE)
    assert check("x", cancel("no longer needed"), "Cancel it.") == "cancel_reason" and not fake.sent
    assert check("x", cancel("no longer needed"), "I don't need it.") is None and len(fake.sent) == 1
    monkeypatch.delenv("VERIFIER")
    assert check("x", cancel("no longer needed"), "I don't need it.") is None and len(fake.sent) == 1, "off by default"
    monkeypatch.setenv("VERIFIER", "cluade")
    with pytest.raises(ValueError):
        check("x", cancel("no longer needed"), "I don't need it.")


@pytest.mark.parametrize("failure", [TimeoutError("slow"), None])
def test_the_change_goes_on_when_claude_fails(failure: Any, claude: Any, caplog: pytest.LogCaptureFixture) -> None:
    claude(failure)
    assert check("x", cancel("no longer needed"), "I don't need it.") is None
    assert "Claude did not check a change" in caplog.text


def test_the_new_home_is_not_guessed() -> None:
    """tau2-bench 109: the luggage already goes to the new home, and the default address is the old one."""
    old = {"address1": "760 Elm Avenue", "address2": "Suite 564", "city": "Houston", "state": "TX", "zip": "77034"}
    moved = "I moved to a new house. Update the order that was sent to my old address, and do not ask me for it."
    call = "change_address", {"order_id": "#W1092119", **old}
    assert check("sophia_martin_8570", call, moved) == "which_address"
    assert check("sophia_martin_8570", call, "Send it to my default address") is None
    assert check("sophia_martin_8570", call, "I moved to 760 Elm Avenue") is None
    assert check("sophia_martin_8570", call, "I moved. Use the address on order #W1603792") is None
    typed = "change_address", {"order_id": "#W1092119", **old, "address1": "1 Lake Road", "address2": ""}
    assert check("sophia_martin_8570", typed, "I moved to a new house at 1 lake road") is None
    # It asks once, also when the wrong address looks like no change at all.
    same = "change_address", {"order_id": "#W1603792", **old}
    reply = talk(fresh_store(), "sophia_martin_8570", [(moved, [same, "Which is new?"]), ("760 is old, the other is new", [
        ("change_address", {"order_id": "#W1603792", "address1": "592 Elm Avenue", "address2": "Suite 978", "city": "Houston",
                            "state": "TX", "zip": "77242"}), "ok"])])
    assert HOW_TO_CONFIRM in reply and "to 592 Elm Avenue" in reply


def test_the_old_suite_does_not_move_along() -> None:
    who, order = "olivia_jackson_1219", "#W3168895"  # now at 208 Cedar Street, Suite 993, San Jose, CA 95119

    def to(street: str, suite: str, zip: str) -> tuple[str, dict[str, str]]:
        return "change_address", {"order_id": order, "address1": street, "address2": suite, "city": "Austin", "state": "TX", "zip": zip}

    asked = "Please ship it to 12 Lake Road, Austin, TX 78701."
    kept, right = to("12 Lake Road", "Suite 993", "78701"), to("12 Lake Road", "", "78701")
    assert check(who, kept, asked) == "old_suite"
    assert check(who, right, asked) is None
    assert check(who, kept, asked + " Suite 993") is None and check(who, kept, asked + " Apt #993") is None
    assert check(who, kept, asked + " Keep the same suite number.") is None
    assert check(who, to("280 Cedar Street", "Suite 993", "95119"), "The house number is 280, not 208.") is None, "a typo"
    assert check(who, to("208 Cedar Street", "Suite 993", "95118"), "The zip code is 95118.") is None, "only a part"
    # The agent corrects itself before the customer is asked anything, also when they then change the zip code.
    fixed = to("12 Lake Road", "", "78702")
    reply = talk(fresh_store(), who, [(asked, [kept, right, "ok"]), ("Sorry, the zip code is 78702.", [
        to("12 Lake Road", "Suite 993", "78702"), fixed, "ok"])])
    assert HOW_TO_CONFIRM in reply and "to 12 Lake Road, Austin, TX 78702" in reply
