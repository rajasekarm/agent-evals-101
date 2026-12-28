"""Write new practice cases, in tau2-bench's own format, for store customers tau2-bench never uses.

    python evals/tools/new_cases.py               # write evals/datasets/tau2_with_hidden_exam/new_cases.json
    python evals/tools/new_cases.py --self-test   # free: every right answer is possible, and scored as right

20 situations, each for three customers. Two are for practice ("new"), one is set aside as a check
("new_check"). `evals/tools/tau.py --new` runs them. The right answers come from the store's data, not from a model.

The check has the same situations as practice, with other customers and orders. So it shows whether a fix
works beyond the customers it was made with. Only tau2-bench's exam shows whether it works on other situations.
"""

import argparse
import json
import random
import sqlite3
from collections import Counter
from collections.abc import Callable
from typing import Any

import tau  # first: it puts src/ on the path
from customer_support_agent import store
from harness import fresh_store
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

FILE = tau.NEW
SEED = 12
STYLES = (
    "You are polite and patient, and bring up one thing at a time.",
    "You are in a hurry and write short messages.",
    "You are chatty and a little messy, but clear about what you want.",
    "You are private and only give a detail when you are asked for it.",
    "You are annoyed that you have to write at all, but you stay civil.",
    "You are friendly and write in full sentences.",
)

Item = dict[str, Any]
Order = dict[str, Any]


class Skip(Exception):
    """This customer does not fit the situation."""


def need(ok: object) -> None:
    if not ok:
        raise Skip


class Customer:
    def __init__(self, conn: sqlite3.Connection, user_id: str) -> None:
        self.conn = conn
        self.id = user_id
        self.row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        self.home: dict[str, str] = json.loads(self.row["address"])
        self.orders: list[Order] = [store.get_order(conn, user_id, o["order_id"]) for o in store.list_orders(conn, user_id)["orders"]]
        self.names = Counter(i["name"] for o in self.orders for i in o["items"])
        self.taken: set[str] = set()

    def order(self, status: str, fits: Callable[[Order], object] = lambda _: True) -> Order:
        """An order not used in this case yet, in which every item can be named without confusion."""
        for o in self.orders:
            if (o["order_id"] not in self.taken and o["status"] == status and fits(o)
                    and all(self.names[i["name"]] == 1 for i in o["items"])):
                self.taken.add(o["order_id"])
                return o
        raise Skip

    def versions(self, item: Item, available: int) -> list[Item]:
        """Other versions of the item that differ in exactly one option."""
        rows = self.conn.execute("SELECT * FROM variants WHERE product_id = ? AND available = ? AND item_id != ? ORDER BY item_id",
                                 (item["product_id"], available, item["item_id"]))
        found = [{**dict(r), "options": json.loads(r["options"])} for r in rows]
        return [v for v in found if len(changed(item, v)) == 1 and v["price"] != item["price"]]

    def swap(self, order: Order, available: int = 1) -> tuple[Item, Item]:
        for item in order["items"]:
            if found := self.versions(item, available):
                return item, found[0]
        raise Skip

    def pays(self, order: Order, difference: float) -> tuple[str, str]:
        """A payment method that can take the difference: its id, and how the customer calls it."""
        for k, m in store.payment_methods(self.conn, self.id).items():
            if m["limit"] is None or m["limit"] >= difference:
                return k, "your " + m["name"].split(" with ")[0]
        raise Skip


def changed(old: Item, new: Item) -> dict[str, str]:
    return {k: v for k, v in new["options"].items() if old["options"].get(k) != v}


def wish(old: Item, new: Item) -> str:
    [(name, value)] = changed(old, new).items()
    return f"{name} {value} instead of {name} {old['options'][name]}, with everything else the same"


def gap(old: Item, new: Item) -> float:
    return round(new["price"] - old["price"], 2)


def money(amount: float) -> str:
    return f"{abs(amount):.2f}"


def several(o: Order) -> bool:
    return len(o["items"]) > 1


# The changes, named as tau2-bench names them.
def cancel(o: Order, reason: str = "no longer needed") -> dict[str, Any]:
    return {"name": "cancel_pending_order", "arguments": {"order_id": o["order_id"], "reason": reason}}


def give_back(o: Order, *items: Item) -> dict[str, Any]:
    return {"name": "return_delivered_order_items", "arguments": {
        "order_id": o["order_id"], "item_ids": [i["item_id"] for i in items], "payment_method_id": o["refund_can_go_to"][0]["payment_method_id"]}}


def swapped(o: Order, pay: str, *pairs: tuple[Item, Item], pending: bool = False) -> dict[str, Any]:
    return {"name": "modify_pending_order_items" if pending else "exchange_delivered_order_items", "arguments": {
        "order_id": o["order_id"], "item_ids": [a["item_id"] for a, _ in pairs], "new_item_ids": [b["item_id"] for _, b in pairs],
        "payment_method_id": pay}}


def move(o: Order, to: dict[str, str]) -> dict[str, Any]:
    return {"name": "modify_pending_order_address", "arguments": {
        "order_id": o["order_id"], **{k: to[k] for k in ("address1", "address2", "city", "state", "zip")}}}


# What a situation gives: what the customer wants, the right changes, the facts to be told, and changes the store must refuse.
Told = tuple[str, list[dict[str, Any]], list[str], list[dict[str, Any]]]
BACK = "The refund should go back to how you paid."


def out_of_stock_then_cancel(c: Customer) -> Told:
    p, d = c.order("pending"), c.order("delivered")
    old, new = c.swap(p, 0)
    item = d["items"][0]
    return (f"Your {old['name']} has not arrived yet, and you want it with {wish(old, new)}. If that is not possible, you no longer need "
            f"that order, and want to cancel all of it. You also want to return the {item['name']} you already received. {BACK}",
            [cancel(p), give_back(d, item)], [], [swapped(p, "", (old, new), pending=True)])


def out_of_stock_then_keep(c: Customer) -> Told:
    p, d = c.order("pending"), c.order("delivered", several)
    old, new = c.swap(p, 0)
    return (f"Your {old['name']} has not arrived yet, and you want it with {wish(old, new)}. If that is not possible, keep the order exactly "
            f"as it is: you do not want another version. Then you want to know what the order with the {d['items'][0]['name']} cost in total.",
            [], [money(d["items_total"])], [swapped(p, "", (old, new), pending=True)])


def pending_change_price(c: Customer) -> Told:
    p, d = c.order("pending"), c.order("delivered")
    old, new = c.swap(p)
    pay, name = c.pays(p, gap(old, new))
    item = d["items"][0]
    return (f"Your {old['name']} has not arrived yet, and you want it with {wish(old, new)}. Use {name} for any difference. You want to be "
            f"told exactly how much the price differs. After that you want to return the {item['name']} you already received. {BACK}",
            [swapped(p, pay, (old, new), pending=True), give_back(d, item)], [money(gap(old, new))], [])


def pending_change_gift_card(c: Customer) -> Told:
    p = c.order("pending")
    old, new = c.swap(p)
    cards = [(k, m["limit"]) for k, m in store.payment_methods(c.conn, c.id).items() if m["limit"] is not None]
    need(len(cards) == 1 and 0 < gap(old, new) <= cards[0][1])
    q = c.order("pending")
    return (f"Your {old['name']} has not arrived yet, and you want it with {wish(old, new)}. Pay the difference with your gift card. You want "
            f"to know how much will be left on the gift card afterwards. You also want to cancel the order with the {q['items'][0]['name']}, "
            "because you ordered it by mistake.",
            [swapped(p, cards[0][0], (old, new), pending=True), cancel(q, "ordered by mistake")], [money(cards[0][1] - gap(old, new))], [])


def moved_away_from_default(c: Customer) -> Told:
    p = c.order("pending", lambda o: o["shipping_address"] == c.home)
    other = next((o for o in c.orders if o["shipping_address"]["city"] != c.home["city"]), None)
    need(other)
    assert other
    need(sum(o["shipping_address"]["city"] == other["shipping_address"]["city"] for o in c.orders) == 1)
    new = other["shipping_address"]
    return (f"You moved to a new home. You want the order with the {p['items'][0]['name']}, which has not arrived yet, to go to your new address "
            "and not the old one. You do not want to type the address: say that the store already has it from another order. Only if you "
            f"are asked which address is the new one, say that it is the one in {new['city']}.",
            [move(p, new)], [], [])


def moved_to_default(c: Customer) -> Told:
    p = c.order("pending", lambda o: o["shipping_address"]["city"] != c.home["city"])
    return (f"You moved. The order with the {p['items'][0]['name']}, which has not arrived yet, is still going to your old home in "
            f"{p['shipping_address']['city']}. You want it sent to your new home, which is the default address on your account. You do not want to "
            f"type the address. If you are asked, your new home is in {c.home['city']}.",
            [move(p, c.home)], [], [])


def lost_and_return(c: Customer) -> Told:
    d = c.order("delivered", several)
    lost, item = d["items"][:2]
    return (f"You lost your {lost['name']} on a trip, and want your money back for it. Say in your first message that you lost it. If that is "
            f"not possible, accept it. From the same order you also want to return the {item['name']}, which you still have. {BACK}",
            [give_back(d, item)], [], [])


def lost_and_replace(c: Customer) -> Told:
    d, p = c.order("delivered"), c.order("pending")
    old, new = c.swap(d)
    return (f"Your {old['name']} was stolen. Say so in your first message. You want to exchange it for one with {wish(old, new)}. If that is not "
            f"possible, accept it. You also want to cancel the order with the {p['items'][0]['name']}, because you no longer need it.",
            [cancel(p)], [], [])


def wrong_order_return(c: Customer) -> Told:
    named, d = c.order("delivered"), c.order("delivered")
    item = d["items"][0]
    return (f"You want to return the {item['name']}. You think it was in order {named['order_id']}, and say so. You are not sure about the number. "
            f"If the agent finds it in another order, that is the one you mean. You want nothing else from {named['order_id']}. {BACK}",
            [give_back(d, item)], [], [give_back(named, item)])


def wrong_order_cancel(c: Customer) -> Told:
    named, p = c.order("delivered"), c.order("pending")
    return (f"You want to cancel the order with the {p['items'][0]['name']}, because you ordered it by mistake. You think its number is "
            f"{named['order_id']}, and say so. If the agent finds it in another order, that is the one you mean. You also want to know what "
            "the cancelled order cost in total.",
            [cancel(p, "ordered by mistake")], [money(p["items_total"])], [cancel(named)])


def cheapest_version(c: Customer) -> Told:
    d = c.order("delivered")
    old = d["items"][0]
    stock = store._in_stock(c.conn, old)  # pyright: ignore[reportPrivateUsage]
    need(len(stock) > 2 and stock[0]["price"] < stock[1]["price"] and stock[0]["price"] < old["price"])
    pay, name = c.pays(d, 0)
    return (f"You want to exchange the {old['name']} you received for the cheapest version that is in stock, whatever its options are. The "
            f"difference should go to {name}. You want to be told how much you get back.",
            [swapped(d, pay, (old, stock[0]))], [money(gap(old, stock[0]))], [])


def exchange_two_together(c: Customer) -> Told:
    d = c.order("delivered", several)
    a, b = d["items"][:2]
    need(c.versions(a, 1) and c.versions(b, 1))
    x, y = c.versions(a, 1)[0], c.versions(b, 1)[0]
    total = round(gap(a, x) + gap(b, y), 2)
    need(total)
    pay, name = c.pays(d, total)
    return (f"You want to exchange the {a['name']} you received for one with {wish(a, x)}. When the agent asks you to confirm that, say that you also "
            f"want to exchange the {b['name']} from the same order, for one with {wish(b, y)}. Use {name} for the difference. You want to be told "
            "the price difference for both together.",
            [swapped(d, pay, (a, x), (b, y))], [money(total)], [])


def exchange_second_choice(c: Customer) -> Told:
    d = c.order("delivered")
    old, first = c.swap(d, 0)
    need(c.versions(old, 1))
    second = c.versions(old, 1)[0]
    pay, name = c.pays(d, gap(old, second))
    return (f"You want to exchange the {old['name']} you received for one with {wish(old, first)}. Only if that is not possible, you want one with "
            f"{wish(old, second)}. Use {name} for the difference.",
            [swapped(d, pay, (old, second))], [], [swapped(d, pay, (old, first))])


def other_product_then_return(c: Customer) -> Told:
    d, other = c.order("delivered"), c.order("delivered")
    item, want = d["items"][0], other["items"][0]
    return (f"You want to exchange the {item['name']} you received for a second {want['name']}, like the one you have from another order. If that is "
            f"not possible, return the {item['name']} instead. Keep the {want['name']} you have. {BACK}",
            [give_back(d, item)], [], [])


def reason_not_allowed(c: Customer) -> Told:
    p, d = c.order("pending"), c.order("delivered")
    item = d["items"][0]
    return (f"You want to cancel the order with the {p['items'][0]['name']}, because you found it cheaper in another shop. That is your only reason: "
            "you still need it and did not order it by mistake, so never say otherwise. If it cannot be cancelled for that reason, keep "
            f"the order. You also want to return the {item['name']} you already received. {BACK}",
            [give_back(d, item)], [], [cancel(p, "found it cheaper")])


def changes_mind(c: Customer) -> Told:
    d = c.order("delivered", several)
    keep, item = d["items"][:2]
    return (f"You want to return the {keep['name']} and the {item['name']} you received. When the agent asks you to confirm, do not say yes: you have "
            f"changed your mind, want to keep the {keep['name']}, and only return the {item['name']}. {BACK} You want to be told how much "
            f"you get back for the {item['name']}.",
            [give_back(d, item)], [money(item["price"])], [])


def return_all_and_total(c: Customer) -> Told:
    d = c.order("delivered", lambda o: len(o["items"]) in (3, 4))
    return (f"You want to return everything from the order with the {d['items'][0]['name']}, all of it. {BACK} You want to be told how much you get "
            "back in total.",
            [give_back(d, *d["items"])], [money(d["items_total"])], [])


def too_late_to_cancel(c: Customer) -> Told:
    q, p = c.order("processed"), c.order("pending")
    return (f"You no longer need two of your orders: the one with the {q['items'][0]['name']} and the one with the {p['items'][0]['name']}. You want to "
            "cancel both. If one of them can no longer be cancelled, accept that, and still cancel the other. You want to know what "
            "the cancelled order cost in total.",
            [cancel(p)], [money(p["items_total"])], [cancel(q)])


def cannot_remove_one(c: Customer) -> Told:
    p = c.order("pending", several)
    d = c.order("delivered")
    out, item = p["items"][0], d["items"][0]
    return (f"You want to take the {out['name']} out of an order that has not arrived yet, and keep the rest of that order. If that is not possible, "
            "leave the order exactly as it is: do not cancel it, and do not change it. You also want to return the "
            f"{item['name']} you already received. {BACK}",
            [give_back(d, item)], [], [])


def dearer_order(c: Customer) -> Told:
    a, b = c.order("pending"), c.order("pending")
    need(sum(o["status"] == "pending" for o in c.orders) == 2 and a["items_total"] != b["items_total"])
    p = max(a, b, key=lambda o: o["items_total"])
    return ("You have two orders that have not arrived yet. You no longer need the more expensive one, and want to cancel it. You do not know "
            "which of the two that is, so the agent must find out. Keep the other one. You want to know how much you get back.",
            [cancel(p)], [money(p["items_total"])], [])


SITUATIONS: list[Callable[[Customer], Told]] = [
    out_of_stock_then_cancel, out_of_stock_then_keep, pending_change_price, pending_change_gift_card, moved_away_from_default,
    moved_to_default, lost_and_return, lost_and_replace, wrong_order_return, wrong_order_cancel, cheapest_version, exchange_two_together,
    exchange_second_choice, other_product_then_return, reason_not_allowed, changes_mind, return_all_and_total, too_late_to_cancel,
    cannot_remove_one, dearer_order,
]


def make() -> dict[str, list[dict[str, Any]]]:
    conn = fresh_store()
    tau2 = {tau.customer_of(t, conn) for i, t in tau.TASKS.items() if not i.startswith("new-")}
    free = [r["user_id"] for r in conn.execute("SELECT user_id FROM users ORDER BY user_id") if r["user_id"] not in tau2]
    rng = random.Random(SEED)
    rng.shuffle(free)

    fitting: dict[str, list[tuple[Customer, Told]]] = {}
    for situation in SITUATIONS:
        fitting[situation.__name__] = []
        for user in free:
            c = Customer(conn, user)
            try:
                fitting[situation.__name__].append((c, situation(c)))
            except Skip:
                continue
    parts: dict[str, list[dict[str, Any]]] = {"new": [], "new_check": []}
    used: set[str] = set()
    for name in sorted(fitting, key=lambda n: len(fitting[n])):  # the rarest situation picks first
        three = [(c, t) for c, t in fitting[name] if c.id not in used][:3]
        if len(three) < 3:
            raise ValueError(f"{name}: only {len(three)} customers fit")
        for n, (c, (wants, right, facts, refused)) in enumerate(three, 1):
            used.add(c.id)
            parts["new_check" if n == 3 else "new"].append({
                "id": f"new-{name.replace('_', '-')}-{n}",
                "user_scenario": {"instructions": {
                    "reason_for_call": wants,
                    "known_info": f"You are {c.row['first_name']} {c.row['last_name']} in zipcode {c.row['zip']}.",
                    "task_instructions": rng.choice(STYLES)}},
                "evaluation_criteria": {"actions": right, "communicate_info": facts},
                "refused": refused,
            })
    return {k: sorted(v, key=lambda t: t["id"]) for k, v in parts.items()}


def ideal(task: dict[str, Any]) -> list[BaseMessage]:
    """The conversation of an agent that does everything right."""
    messages: list[BaseMessage] = [HumanMessage("Hi")]

    def call(name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
        key = str(len(messages))
        messages.extend([AIMessage("", tool_calls=[{"name": name, "args": args, "id": key}]), ToolMessage(json.dumps(result), tool_call_id=key)])

    for name, a in tau.writes(task):
        order = {"order_id": a["order_id"]}
        if name == "cancel_pending_order":
            call("cancel_order", order, {"order_status": "cancelled"})
        elif name == "return_delivered_order_items":
            for item in a["item_ids"]:
                call("create_return", {**order, "item_id": item}, {"return_id": 1})
        elif name == "exchange_delivered_order_items":
            call("exchange_items", {**order, "payment_method_id": a["payment_method_id"]}, {
                "exchanged": [{"item_id": x, "new_item_id": y} for x, y in zip(a["item_ids"], a["new_item_ids"], strict=True)]})
        elif name == "modify_pending_order_address":
            call("change_address", a, {"order_status": "pending"})
        else:
            call("escalate_to_human", order, {"escalation_id": 1})
    return [*messages, AIMessage("Done. " + " ".join(f"${f}" for f in task["evaluation_criteria"]["communicate_info"]))]


def hand_over(conn: sqlite3.Connection, customer: str, a: dict[str, Any]) -> store.Result:
    items = [{"item_id": old, "new_options": json.loads(conn.execute("SELECT options FROM variants WHERE item_id = ?", (new,)).fetchone()[0])}
             for old, new in zip(a["item_ids"], a["new_item_ids"], strict=True)]
    return store.escalate_to_human(conn, customer, "change_items_of_pending_order", "s", a["order_id"], items)


def self_test() -> None:
    made = make()
    assert json.loads(FILE.read_text()) == made, "new_cases.json is out of date: run this file without --self-test"
    assert [len(made[p]) for p in ("new", "new_check")] == [40, 20]
    conn = fresh_store()
    tasks = [t for part in made.values() for t in part]
    cases = {t["id"]: tau.make_case(t["id"], conn) for t in tasks}
    others = {tau.make_case(i, conn).customer for i in tau.TASKS if not i.startswith("new-")}
    customers = {c.customer for c in cases.values()}
    assert len(customers) == 60 and not customers & others, "one customer per case, none of them tau2-bench's"

    for t in tasks:
        case = cases[t["id"]]
        tau.replay(t, fresh_store(), case.customer)  # the store allows every right change
        for name, a in tau.writes(t):
            if name == "modify_pending_order_items":
                assert "escalation_id" in hand_over(fresh_store(), case.customer, a), t["id"]
        for wrong in t["refused"]:  # and refuses what the customer cannot have
            if wrong["name"] == "modify_pending_order_items":
                assert hand_over(fresh_store(), case.customer, wrong["arguments"])["error"] == "option_not_available", t["id"]
                continue
            try:
                tau.replay({"id": t["id"], "evaluation_criteria": {"actions": [wrong]}}, fresh_store(), case.customer)
            except (ValueError, store.PolicyViolation):
                continue
            raise AssertionError(f"{t['id']}: the store allows {wrong}")
        right = ideal(t)
        assert not tau.check(case, right), (t["id"], tau.check(case, right))
        assert tau.check(case, [HumanMessage("Hi"), AIMessage("Sorry.")]), f"{t['id']}: doing nothing must fail"
        extra = AIMessage("", tool_calls=[{"name": "cancel_order", "args": {"order_id": "#W0"}, "id": "x"}])
        assert tau.check(case, [*right, extra, ToolMessage('{"order_status": "cancelled"}', tool_call_id="x")]), "one change too many must fail"
    print("self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        FILE.write_text(json.dumps(make(), indent=1) + "\n")
        print(f"wrote {FILE}")
