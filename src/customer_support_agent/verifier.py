"""A second look at a change, before the customer is asked to say yes to it.

store.py refuses what the rules forbid. This catches what the rules allow but the customer did
not ask for, such as exchanging the wrong one of their two laptops. `objection` compares the
change with the customer's own words and returns the reason to give back to the agent, or None.

The checks here are code, not a model: free, and the same answer every time. They do not judge what
needs real understanding: they ask which of two addresses is the new home, but cannot tell. With VERIFIER=claude, Claude
looks at what they let through (claude_check.py). That costs money, so it is off unless asked for.

Being wrong here is cheap, on purpose. An objection only makes the agent ask the customer. Once they
have answered it is not raised again, so it cannot block for good. The one exception is the reason
for a cancellation: that must be in the customer's words, because the policy depends on it.
"""

import json
import os
import re
import sqlite3
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from . import claude_check, store

ERROR = "check_with_customer"

# What counts as saying each of the two reasons the policy accepts.
# ponytail: a list of English phrases. An unusual wording costs one more question, not a wrong cancellation.
_REASON = {
    "no longer needed": re.compile(
        r"\bno longer (need|want|require)|\b(not|\w+n't|never)( \w+){0,2} (need|want|require)|\bno (more )?(need|use) (for|of)\b|"
        r"\bchanged my mind\b|\b(\w+n't|cannot|not)( be able to)? use\b|\bunneeded\b|\bunwanted\b"),
    "ordered by mistake": re.compile(r"\bmistake|\baccident|\bby error\b|\bin error\b|\bwrong (item|order|one|thing)|\bmeant to order\b"),
}
_MOVED = re.compile(r"\b(moved|moving|(new|old) (home|house|place|apartment|address))\b")
_KEEP_SUITE = re.compile(r"\b(same|keep|still)\b.{0,20}\b(suite|apartment|apt|unit)\b")
_ALL = re.compile(r"\b(both|all(?! other)|every|everything|each)\b")
_DEAREST = re.compile(r"\b(more|most) expensive\b|\b(pricier|priciest|dearer|dearest)\b")
_CHEAPEST = re.compile(r"\b(less|least) expensive\b|\bcheap(er|est)\b")
_SWAP = re.compile(r"\b(exchang\w*|swap\w*|replac\w*)\b")


def mode() -> str:
    """off (to measure the agent without it), code (the default), or claude (code first, then Claude)."""
    value = os.environ.get("VERIFIER") or "on"
    if value not in ("on", "off", "claude"):  # a typo must not quietly measure something else
        raise ValueError(f"VERIFIER is {value!r}, but it can only be on, off or claude")
    return "code" if value == "on" else value


def objection(
    conn: sqlite3.Connection, customer_id: str, messages: list[BaseMessage], tool: str, args: dict[str, Any], summary: str,
) -> store.Result | None:
    """Why this change should not be put to the customer yet, or None if nothing speaks against it.

    `summary` is the change in words, as the customer would be shown it.
    """
    if mode() == "off":
        return None
    found = by_rules(conn, customer_id, messages, tool, args)
    return by_claude(messages, summary) if summary and not found and mode() == "claude" else found


def by_claude(messages: list[BaseMessage], summary: str) -> store.Result | None:
    """Ask Claude, unless it has already judged this same change since the customer last spoke."""
    if _answered(messages, {"check": "claude", "about": summary}):
        return None
    last = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    for m in messages[last:]:
        if isinstance(m, ToolMessage) and (result := _json(m)):
            if result.get("confirmation_needed") == summary:
                return None
            if (result.get("check"), result.get("about")) == ("claude", summary):
                return result
    problem = claude_check.problem(messages, summary)
    return _object("claude", summary, problem) if problem else None


def by_rules(
    conn: sqlite3.Connection, customer_id: str, messages: list[BaseMessage], tool: str, args: dict[str, Any],
) -> store.Result | None:
    said = [m.text.lower().replace("’", "'") for m in messages if isinstance(m, HumanMessage)]
    if tool == "cancel_order":
        return _cancel_reason(said, args["reason"])
    if tool == "change_address":
        found = _which_address(conn, customer_id, said, args) or _old_suite(conn, customer_id, said, args)
        return None if found is None or _answered(messages, found) else found
    if tool not in ("create_return", "exchange_items"):
        return None
    order = store.get_order(conn, customer_id, args["order_id"])
    ids = [args["item_id"]] if tool == "create_return" else [i["item_id"] for i in args["items"]]
    found = [_which_one(conn, customer_id, messages, said, order, item, tool) for item in order["items"] if item["item_id"] in ids]
    if tool == "create_return":
        item = next(i for i in order["items"] if i["item_id"] == args["item_id"])
        found.append(_meant_an_exchange(conn, customer_id, said, order, item))
    found.append(_other_payment(conn, customer_id, said, order, tool, args))
    return next((o for o in found if o and not _answered(messages, o)), None)


def _which_address(conn: sqlite3.Connection, customer_id: str, said: list[str], args: dict[str, Any]) -> store.Result | None:
    """The customer moved, and the agent looked up the address instead of being told it. Is it the new one?"""
    text, account = "\n".join(said), store.list_orders(conn, customer_id)
    if not _MOVED.search(text) or args["address1"].lower() in text:
        return None
    used: dict[str, list[str]] = {store.one_line(account["default_address"]): ["the default address"]}
    for o in account["orders"]:
        used.setdefault(o["ships_to"], []).append(f"{o['order_id']} ({', '.join(o['items'])})")
    new = store.one_line({"address2": "", **args})
    if new not in used or len(used) < 2:
        return None
    if any(o["order_id"].lower() in text for o in account["orders"] if o["ships_to"] == new and o["order_id"] != args["order_id"]):
        return None  # "the address on order #W..."
    listed = "; ".join(f"{address}, used for {', '.join(where)}" for address, where in used.items())
    return _object("which_address", args["order_id"], (
        f"The customer moved, and their account has {len(used)} addresses: "
        f"{listed}. The default address may be the old one. "
        "Name the ones that fit what they said, with the order each is used for, and ask which is the new one."))


def _old_suite(conn: sqlite3.Connection, customer_id: str, said: list[str], args: dict[str, Any]) -> store.Result | None:
    """The customer wrote out a new address, and the agent added a suite they did not mention: the one of the old address."""
    suite, account = args.get("address2", "").strip(), store.list_orders(conn, customer_id)
    if not suite or _says("\n".join(said), suite.split()[-1]) or any(_KEEP_SUITE.search(s) for s in said):
        return None
    known = [store.one_line(account["default_address"]), *(o["ships_to"] for o in account["orders"])]
    if any(a.lower().startswith(f"{args['address1'].strip()}, {suite}, ".lower()) for a in known):
        return None  # looked up as a whole, suite included
    now = next((o["ships_to"] for o in account["orders"] if o["order_id"] == args["order_id"]), "")
    if now.endswith(args["zip"].strip()):
        return None  # still the same area, so it may only correct the street
    return _object("old_suite", store.one_line(args), (
        f"The customer did not say '{suite}' for this address. An old suite does not belong to a new address: "
        "call change_address again without address2. If they did mean to keep it, ask them."))


def _object(check: str, about: str, detail: str) -> store.Result:
    return {"error": ERROR, "check": check, "about": about, "detail": f"Nothing was changed. {detail}"}


def _json(message: ToolMessage) -> store.Result:
    try:
        result = json.loads(message.text)
    except json.JSONDecodeError:
        return {}
    return result if isinstance(result, dict) else {}


def _answered(messages: list[BaseMessage], new: store.Result) -> bool:
    """Was this same objection raised before the customer's last message? Then they have had their say."""
    last = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    for m in messages[:last]:
        if isinstance(m, ToolMessage) and m.text.startswith(f'{{"error": "{ERROR}"'):
            old = json.loads(m.text)
            if (old.get("check"), old.get("about")) == (new["check"], new["about"]):
                return True
    return False


def _says(text: str, value: str) -> bool:
    """Is this option in the text, as whole words? "15 inch" is "15-inch", and "i7" is not "i75"."""
    words, wanted = store._plain(text), store._plain(value)  # pyright: ignore[reportPrivateUsage]
    return bool(wanted) and any(words[i:i + len(wanted)] == wanted for i in range(len(words)))


def _cancel_reason(said: list[str], reason: str) -> store.Result | None:
    if any(_REASON[reason].search(s) for s in said):
        return None
    return _object("cancel_reason", reason, (
        f"The customer has not said that this order is '{reason}'. If they gave another reason, it is not accepted: "
        "explain the two that are. If they gave none, ask which of the two applies, 'no longer needed' or "
        "'ordered by mistake'. Never choose one for them."))


def _which_one(
    conn: sqlite3.Connection, customer_id: str, messages: list[BaseMessage], said: list[str], order: store.Result,
    item: store.Result, tool: str,
) -> store.Result | None:
    """The customer has several of this product, and nothing they said tells which one they mean."""
    orders = [
        store.get_order(conn, customer_id, row["order_id"]) for row in store.list_orders(conn, customer_id)["orders"]
        if row["status"] in ("delivered", "return requested")
    ]
    same = [(o, i) for o in orders for i in o["items"] if i["product_id"] == item["product_id"]]
    others = [(o, i) for o, i in same if (o["order_id"], i["item_id"]) != (order["order_id"], item["item_id"])]
    if not others:
        return None
    text, name = "\n".join(said), item["name"].lower()
    listed = "; ".join(f"{store._describe(i)}, in {o['order_id']}" for o, i in same)  # pyright: ignore[reportPrivateUsage]

    def ask(why: str) -> store.Result:
        return _object("which_item", item["item_id"],
                       f"The customer has more than one {item['name']}: {listed}. {why}")

    if f"{item['price']:.2f}" in text or item["item_id"] in text:
        return None  # nothing is clearer than the exact price or the item's id
    if tool == "create_return":  # in an exchange, "the cheaper one" may be the new item
        # The latest message that says so counts: people change their minds.
        by_price = next((s for s in reversed(said) if _DEAREST.search(s) or _CHEAPEST.search(s)), "")
        dearest, cheapest = bool(_DEAREST.search(by_price)), bool(_CHEAPEST.search(by_price))
        if dearest != cheapest:
            right = (max if dearest else min)(i["price"] for _, i in same)
            return None if item["price"] == right else ask(
                f"They asked for the {'more' if dearest else 'less'} expensive one, which costs ${right:.2f}, not this one.")

    plural = re.escape(name[:-1] + "ves" if name.endswith("f") else name + "s")
    if _ALL.search(text) or (not name.endswith("s") and re.search(rf"\b{plural}\b", text)):
        return None  # they mean more than one of them
    if any(_says(text, v) and all(i["options"].get(k) != v for _, i in others) for k, v in item["options"].items()):
        return None  # they described it in a way that fits only this one
    if all(o["order_id"] != order["order_id"] for o, _ in others):  # then the order is enough to tell
        elsewhere = {i["name"] for o, _ in others for i in o["items"]}
        if order["order_id"].removeprefix("#W") in text or any(
                _says(text, i["name"]) for i in order["items"] if i["name"] not in elsewhere):
            return None  # they gave its number, or named something else that came with it
    ids = {o["order_id"] for o, _ in same}
    if len(ids) > 1 and any(isinstance(m, AIMessage) and all(o in m.text for o in ids) for m in messages):
        return None  # they were shown all of them, and answered
    return ask("They have not said which one they mean. List these to them and ask.")


def _meant_an_exchange(
    conn: sqlite3.Connection, customer_id: str, said: list[str], order: store.Result, item: store.Result,
) -> store.Result | None:
    """They want another version of this product in its place, which is an exchange, not a return."""
    if order["status"] != "delivered":
        return None
    products = {n for o in store.list_orders(conn, customer_id)["orders"] for n in o["items"]} - {item["name"]}
    about_this = [s for s in said if _SWAP.search(s) and not any(_says(s, p) for p in products)]
    wanted: dict[str, None] = {}
    for row in conn.execute("SELECT options FROM variants WHERE product_id = ? AND available = 1", (item["product_id"],)):
        for name, value in json.loads(row["options"]).items():
            if value != item["options"].get(name) and any(_says(s, value) for s in about_this):
                wanted[f"{name} {value}"] = None
    if not wanted:
        return None
    return _object("exchange_instead", item["item_id"], (
        f"The customer spoke of another version in its place, and this same product comes in: {', '.join(wanted)}. That is "
        "an exchange, which the rules allow, not a different product. Tell them, and ask if they want the exchange or "
        "the return."))


def _other_payment(
    conn: sqlite3.Connection, customer_id: str, said: list[str], order: store.Result, tool: str, args: dict[str, Any],
) -> store.Result | None:
    """The customer named one of their payment methods, and this change uses another."""
    methods = {k: m["name"] for k, m in store.payment_methods(conn, customer_id).items()}
    original = next((r["payment_method_id"] for r in order["refund_can_go_to"] if r["original"]), "")
    if tool == "create_return":  # a refund can go to only some of them
        methods = {r["payment_method_id"]: r["name"] for r in order["refund_can_go_to"]}
    used = args.get("refund_to") or args.get("payment_method_id") or original

    def named(text: str) -> set[str]:
        found: set[str] = set()
        for method, name in methods.items():
            kind = name.split(" ")[0].lower()  # visa, mastercard, paypal or gift
            words = ["gift ?card"] if kind == "gift" else [kind, *re.findall(r"\d{4}$", name)]
            if re.search(rf"\b({'|'.join(words)})\b", text):
                found.add(method)
        return found | ({original} & methods.keys() if "original" in text else set())

    asked_for = set[str]().union(*map(named, said))
    if not asked_for or used in asked_for:
        return None
    return _object("payment_method", args["order_id"], (
        f"The customer asked for the {' or the '.join(methods[k] for k in sorted(asked_for))}, which can be used here, but this "
        f"uses the {methods.get(used, used)}. Use the one they asked for: {', '.join(sorted(asked_for))}."))
