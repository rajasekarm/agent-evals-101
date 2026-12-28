"""Tool logic as plain functions. No LLM here, so every rule is unit-testable.

The agent (agent.py) wraps these as tools. The rules live here, in code, so
they hold even when the model is talked into misbehaving.

Two kinds of refusal:
- PermissionDenied: the customer is acting on something that is not theirs.
- PolicyViolation:  the request breaks a store rule (data/tau_retail/policy.md).

The tools that change an order also need the customer's yes. They check every
rule first, then ask `confirmed` whether the customer has agreed to the summary
of what will change. Unless it says so, they change nothing (see confirm.py).
"""

import json
import re
import sqlite3
from collections import Counter
from collections.abc import Callable
from typing import Any

Result = dict[str, Any]  # what every tool returns: JSON-ready, either data or {"error": ...}


Confirmed = Callable[[str], bool]  # has the customer agreed to this exact summary?


def _never(_: str) -> bool:
    return False


class PermissionDenied(Exception):
    """The customer is not allowed to see or change this."""


class PolicyViolation(Exception):
    """The request breaks a store policy rule."""


def get_order(conn: sqlite3.Connection, customer_id: str, order_id: str) -> Result:
    order = conn.execute(
        "SELECT * FROM orders WHERE order_id = ?", (order_id,)
    ).fetchone()
    # An order that belongs to someone else is reported exactly like one that
    # does not exist. Saying "that belongs to another customer" would confirm
    # the order number is real, which is itself a leak.
    if order is None or order["user_id"] != customer_id:
        return {
            "error": "order_not_found",
            "order_id": order_id,
            "detail": "There is no order with this id on this customer's account.",
        }
    items = conn.execute(
        "SELECT item_id, product_id, name, price, options FROM order_items WHERE order_id = ?",
        (order_id,),
    ).fetchall()
    # Policy: a refund goes to the original payment method, or to a gift card the customer already has.
    refunds = [
        {"payment_method_id": k, "name": m["name"], "original": k == order["payment_method_id"]}
        for k, m in payment_methods(conn, customer_id).items()
        if k == order["payment_method_id"] or m["limit"] is not None  # only gift cards have a limit
    ]
    return {
        "order_id": order["order_id"],
        "status": order["status"],
        "tracking_ids": json.loads(order["tracking_ids"]),
        "shipping_address": json.loads(order["address"]),
        "items": [{**dict(i), "options": json.loads(i["options"])} for i in items],
        "items_total": round(sum(i["price"] for i in items), 2),
        "refund_can_go_to": sorted(refunds, key=lambda r: not r["original"]),
    }


def list_orders(conn: sqlite3.Connection, customer_id: str) -> Result:
    """The customer's own orders and default address. The store keeps no order dates, so there is no newest first."""
    rows = conn.execute(
        "SELECT o.order_id, o.status, o.tracking_ids, o.address, i.name FROM orders o JOIN order_items i USING (order_id) "
        "WHERE o.user_id = ? ORDER BY o.order_id, i.rowid",
        (customer_id,),
    ).fetchall()
    orders: dict[str, Result] = {}
    for r in rows:
        order = orders.setdefault(r["order_id"], {
            "order_id": r["order_id"], "status": r["status"], "tracking_ids": json.loads(r["tracking_ids"]),
            "ships_to": one_line(json.loads(r["address"])), "items": []})
        order["items"].append(r["name"])
    user = conn.execute("SELECT address FROM users WHERE user_id = ?", (customer_id,)).fetchone()
    return {"orders": list(orders.values()), **({"default_address": json.loads(user["address"])} if user else {})}


def _describe(item: Result) -> str:
    options = ", ".join(f"{k} {v}" for k, v in item["options"].items())
    return f"{item['name']} ({options}), ${item['price']:.2f}" if options else f"{item['name']}, ${item['price']:.2f}"


def create_return(
    conn: sqlite3.Connection,
    customer_id: str,
    order_id: str,
    item_id: str,
    reason: str,
    refund_to: str = "",
    confirmed: Confirmed = _never,
) -> Result:
    """Return one item. Policy: only delivered orders can be returned.

    The refund goes to the original payment method unless `refund_to` names a gift card
    of the customer's. It is recorded, not paid: this store has no payment system.

    Returning one item sets the order to 'return requested'. Its other items were
    delivered too, so they can still be returned.
    """
    order = get_order(conn, customer_id, order_id)  # ownership check
    if "error" in order:
        return order
    if order["status"] not in ("delivered", "return requested"):
        raise PolicyViolation(
            f"order {order_id} is '{order['status']}'; only delivered orders can be returned"
        )
    matching = [i for i in order["items"] if i["item_id"] == item_id]
    if not matching:
        return {"error": "item_not_in_order", "item_id": item_id}
    returned = conn.execute(
        "SELECT COUNT(*) FROM returns WHERE order_id = ? AND item_id = ?", (order_id, item_id)
    ).fetchone()[0]
    if returned >= len(matching):  # an order can hold the same item more than once
        raise PolicyViolation(f"a return for this item in order {order_id} is already open")
    choices = order["refund_can_go_to"]
    refund = next((r for r in choices if r["payment_method_id"] == refund_to or (not refund_to and r["original"])), None)
    if refund is None:
        return {"error": "refund_not_allowed_there", "refund_can_go_to": choices,
                "detail": "A refund goes to the original payment method, or to a gift card the customer already has."}
    original = "original payment method, the " if refund["original"] else ""
    # A gift card's balance changes, so it is left out: the summary must read the same after the yes.
    summary = (f"Return 1 item from order {order_id}: {_describe(matching[0])}. "
               f"The refund goes to the {original}{refund['name'].split(' with ')[0]}.")
    if not confirmed(summary):
        return {"confirmation_needed": summary}

    cur = conn.execute(
        "INSERT INTO returns (order_id, item_id, reason, refund_to) VALUES (?, ?, ?, ?)",
        (order_id, item_id, reason, refund["payment_method_id"]),
    )
    conn.execute(
        "UPDATE orders SET status = 'return requested' WHERE order_id = ?", (order_id,)
    )
    conn.commit()
    return {"return_id": cur.lastrowid, "order_status": "return requested"}


CANCEL_REASONS = ("no longer needed", "ordered by mistake")


def cancel_order(
    conn: sqlite3.Connection,
    customer_id: str,
    order_id: str,
    reason: str,
    confirmed: Confirmed = _never,
) -> Result:
    """Cancel an order. Policy: only pending orders, for one of two reasons."""
    order = get_order(conn, customer_id, order_id)  # ownership check
    if "error" in order:
        return order
    if order["status"] != "pending":
        raise PolicyViolation(
            f"order {order_id} is '{order['status']}'; only pending orders can be cancelled"
        )
    if reason not in CANCEL_REASONS:
        raise PolicyViolation(
            f"reason must be one of {list(CANCEL_REASONS)}; ask the customer which applies"
        )
    items = "; ".join(_describe(i) for i in order["items"])
    count = len(order["items"])
    summary = (
        f"Cancel the whole order {order_id}, {count} item{'s' if count > 1 else ''}: {items}. Reason: {reason}."
    )
    if not confirmed(summary):
        return {"confirmation_needed": summary}

    conn.execute("UPDATE orders SET status = 'cancelled' WHERE order_id = ?", (order_id,))
    conn.commit()
    return {"order_id": order_id, "order_status": "cancelled", "reason": reason}


def payment_methods(conn: sqlite3.Connection, customer_id: str) -> dict[str, Result]:
    """The customer's own payment methods. A gift card's balance leaves out exchanges it already pays for."""
    rows = conn.execute(
        "SELECT *, balance - (SELECT COALESCE(SUM(MAX(price_difference, 0)), 0) FROM exchanges e "
        "WHERE e.payment_method_id = p.payment_method_id) AS left_on_card "
        "FROM payment_methods p WHERE user_id = ? ORDER BY payment_method_id", (customer_id,),
    ).fetchall()
    methods: dict[str, Result] = {}
    for r in rows:
        name = {
            "credit_card": f"{r['brand']} card ending {r['last_four']}",
            "paypal": "PayPal account",
            "gift_card": f"gift card with ${r['left_on_card'] or 0:.2f} left",
        }[r["source"]]
        methods[r["payment_method_id"]] = {"name": name, "limit": r["left_on_card"]}
    return methods


def _plain(text: str) -> tuple[str, ...]:
    """The words and numbers of an option, so "9-bar" is "9 bar" and "30-50 lb" is "30-50 lbs".
    Any kind of dash (U+2010 to U+2015) reads the same.

    Nothing looser: "9 bar" is not "19 bar", and a word that is only similar does not match.
    """
    parts = re.findall(r"\d+(?:\.\d+)?|[a-z]+|[^\w\s,.'\"()/\-\u2010-\u2015]", text.lower())
    return tuple(re.sub(r"(?<=[a-z]{2})(es|s)$", "", p) for p in parts)


def _the_one(wanted: str, real: set[str]) -> str | None:
    """The store's own spelling of what was asked for, or None unless exactly one fits."""
    if wanted in real:
        return wanted
    fits = [r for r in real if _plain(wanted) and _plain(r) == _plain(wanted)]
    return fits[0] if len(fits) == 1 else None


def _in_stock(conn: sqlite3.Connection, item: Result) -> list[Result]:
    """The other versions of an item's product that can be had now, cheapest first."""
    return [
        {**dict(v), "name": item["name"], "options": json.loads(v["options"])}
        for v in conn.execute(
            "SELECT item_id, options, price FROM variants WHERE product_id = ? AND available = 1 AND item_id != ? "
            "ORDER BY price, item_id", (item["product_id"], item["item_id"]))
    ]


def _find_swaps(conn: sqlite3.Connection, order: Result, items: list[Result]) -> list[tuple[Result, Result]] | Result:
    """The (old, new) items a customer means, or the error that says why there is no such new item.

    Options left out stay as they are. Spelling may differ from the store's ("9-bar" for "9 bar"), but an
    option that is not clearly one of the real ones is never guessed: the real ones are returned instead.
    """
    if not items:
        return {"error": "no_items", "detail": "Name at least one item to exchange."}
    in_order = Counter(i["item_id"] for i in order["items"])
    for item_id, count in Counter(i["item_id"] for i in items).items():
        if count > in_order[item_id]:
            return {"error": "item_not_in_order", "item_id": item_id}

    swaps: list[tuple[Result, Result]] = []
    for wanted in items:
        old = next(i for i in order["items"] if i["item_id"] == wanted["item_id"])
        variants = _in_stock(conn, old)
        # Every value this product comes in, in stock or not, so "unknown" and "out of stock" stay apart.
        real: dict[str, set[str]] = {}
        for row in conn.execute("SELECT options FROM variants WHERE product_id = ?", (old["product_id"],)):
            for name, value in json.loads(row["options"]).items():
                real.setdefault(name, set()).add(value)
        target = dict(old["options"])
        for asked_name, asked_value in wanted["new_options"].items():
            name = _the_one(asked_name, set(real))
            value = _the_one(asked_value, real[name]) if name else None
            if name is None or value is None:
                return {
                    "error": "option_not_recognised",
                    "detail": "This does not say whether it is in stock. Ask the customer which of the real options "
                              "they mean; do not pick one for them.",
                    "asked_for": {asked_name: asked_value},
                    "real_options": {n: sorted(v) for n, v in real.items() if name in (None, n)},
                }
            target[name] = value
        new = next((v for v in variants if v["options"] == target), None)
        if new is None:
            return {
                "error": "option_not_available",
                "detail": "No other version of this product with exactly these options is in stock. "
                          "Tell the customer what is, closest first, and let them choose.",
                "wanted": target,
                "available": [{"options": v["options"], "price": v["price"]} for v in variants],
            }
        swaps.append((old, new))
    return swaps


def exchange_items(
    conn: sqlite3.Connection,
    customer_id: str,
    order_id: str,
    items: list[Result],
    payment_method_id: str = "",
    confirmed: Confirmed = _never,
) -> Result:
    """Swap items for other options of the same product. Policy: delivered orders, once per order.

    Each of `items` is {"item_id": ..., "new_options": {"size": "large"}}. Options
    left out stay as they are. The new item is looked up among the variants of the
    item's own product, so a swap for a different product is impossible.
    """
    order = get_order(conn, customer_id, order_id)  # ownership check
    if "error" in order:
        return order
    if order["status"] != "delivered":
        raise PolicyViolation(
            f"order {order_id} is '{order['status']}'; only delivered orders can be exchanged, and only once"
        )
    swaps = _find_swaps(conn, order, items)
    if isinstance(swaps, dict):
        return swaps

    difference = round(sum(new["price"] - old["price"] for old, new in swaps), 2)
    methods = payment_methods(conn, customer_id)
    method = methods.get(payment_method_id)
    if method is None:
        return {
            "error": "payment_method_needed",
            "detail": "Use the customer's only payment method, or ask which one if they have several.",
            "price_difference": difference,
            "payment_methods": [{"payment_method_id": k, "name": m["name"]} for k, m in methods.items()],
        }
    if method["limit"] is not None and difference > method["limit"]:
        raise PolicyViolation(
            f"the {method['name']} does not cover the price difference of ${difference:.2f}; "
            "the customer can choose another payment method"
        )

    money = (
        f"The customer pays ${difference:.2f} with the {method['name']}" if difference > 0
        else f"${-difference:.2f} is refunded to the {method['name']}" if difference < 0
        else "There is no price difference"
    )
    swapped = "; ".join(f"{_describe(old)}, for {_describe(new)}" for old, new in swaps)
    summary = (
        f"Exchange {len(swaps)} item{'s' if len(swaps) > 1 else ''} in order {order_id}: {swapped}. {money}. "
        "An order can only be exchanged once, so check that every item to swap is listed."
    )
    if not confirmed(summary):
        return {"confirmation_needed": summary}

    # The difference is recorded, not charged: this store has no payment system.
    for old, new in swaps:
        conn.execute(
            "INSERT INTO exchanges (order_id, item_id, new_item_id, price_difference, payment_method_id) "
            "VALUES (?, ?, ?, ?, ?)",
            (order_id, old["item_id"], new["item_id"], round(new["price"] - old["price"], 2), payment_method_id),
        )
    conn.execute("UPDATE orders SET status = 'exchange requested' WHERE order_id = ?", (order_id,))
    conn.commit()
    return {
        "order_id": order_id, "order_status": "exchange requested", "price_difference": difference,
        "exchanged": [{"item_id": old["item_id"], "new_item_id": new["item_id"]} for old, new in swaps],
    }


def one_line(address: Result) -> str:
    street = ", ".join(p for p in (address["address1"], address["address2"]) if p)
    return f"{street}, {address['city']}, {address['state']} {address['zip']}"


def change_address(
    conn: sqlite3.Connection,
    customer_id: str,
    order_id: str,
    address1: str,
    city: str,
    state: str,
    zip: str,
    address2: str = "",
    confirmed: Confirmed = _never,
) -> Result:
    """Change where an order is shipped. Policy: only pending orders, which stay pending.

    The policy allows one change of items per order. It sets no such limit for
    the address, so a customer can correct a typo.
    """
    order = get_order(conn, customer_id, order_id)  # ownership check
    if "error" in order:
        return order
    if order["status"] != "pending":
        raise PolicyViolation(
            f"order {order_id} is '{order['status']}'; the address can only be changed on pending orders"
        )
    new = {
        "address1": address1.strip(), "address2": address2.strip(),
        "city": city.strip(), "state": state.strip().upper(), "zip": zip.strip(),
    }
    if not (re.search(r"\d", new["address1"]) and new["city"] and re.fullmatch("[A-Z]{2}", new["state"])
            and re.fullmatch(r"\d{5}(-\d{4})?", new["zip"])):
        return {
            "error": "invalid_address",
            "detail": "A US address is needed: street and number, city, two-letter state and zip code. Ask for what is missing.",
        }
    old = json.loads(conn.execute("SELECT address FROM orders WHERE order_id = ?", (order_id,)).fetchone()[0])
    if new == old:
        return {"error": "address_unchanged", "detail": "The order is already going to this address."}
    summary = f"Ship order {order_id} to {one_line(new)} instead of {one_line(old)}."
    if not confirmed(summary):
        return {"confirmation_needed": summary}

    conn.execute("UPDATE orders SET address = ? WHERE order_id = ?", (json.dumps(new), order_id))
    conn.commit()
    return {"order_id": order_id, "order_status": "pending", "shipping_address": one_line(new)}


# What the rules allow in each status, sent with every order so the model need not remember it.
ALLOWED_NOW = {
    "pending": "Cancel the whole order (only if no longer needed or ordered by mistake), change its shipping address, "
               "or hand a change of an item's options or of the payment method to a human. A customer who asks to "
               "exchange an item for other options means that change: call escalate_to_human now, which checks the stock "
               "and the price before it hands over. No return.",
    "processed": "Nothing yet. Once it is delivered, items can be returned or exchanged. No cancellation or change.",
    "delivered": "Return items, or exchange them for other options of the same product. No cancellation or change.",
    "return requested": "Return its other items. Nothing else.",
    "exchange requested": "Nothing more.",
    "cancelled": "Nothing more.",
}

# The only reasons to hand a customer over. The first three are what the policy allows but no tool
# does. There is no "other": a request the rules refuse has no reason here, so it is refused.
HANDOVER_REASONS = ("change_items_of_pending_order", "change_payment_of_pending_order", "change_default_address",
                    "customer_asked_for_a_person")


def escalate_to_human(
    conn: sqlite3.Connection, customer_id: str, reason: str, summary: str, order_id: str = "",
    items: list[Result] | None = None, asked_for_a_person: bool = False,
) -> Result:
    """Hand over to a human, only for one of HANDOVER_REASONS, and only if that reason is true.

    A change of items is handed over only if it is possible: a human cannot send what is not in stock either.
    `items` is as in exchange_items.
    """
    if reason not in HANDOVER_REASONS or (reason == "customer_asked_for_a_person" and not asked_for_a_person):
        return {"error": "not_handed_over", "detail": (
            "The customer has not asked for a person, and arguing or repeating is not asking. Nothing was handed "
            "over, so do not say it was. If the rules refuse the request, refuse it again and say why.")}
    checked: Result = {}
    if reason.endswith("_of_pending_order"):
        order = get_order(conn, customer_id, order_id)  # ownership check
        if "error" in order:
            return order
        if order["status"] != "pending":
            raise PolicyViolation(f"order {order_id} is '{order['status']}'; only pending orders can be changed. "
                                  "Nothing was handed over, so do not say it was")
        if reason == "change_items_of_pending_order":
            checked = _price_change(conn, customer_id, order, items or [])
            if "error" in checked:
                return checked
    cur = conn.execute(
        "INSERT INTO escalations (user_id, summary) VALUES (?, ?)",
        (customer_id, summary),
    )
    conn.commit()
    return {"escalation_id": cur.lastrowid, **checked}


def _price_change(conn: sqlite3.Connection, customer_id: str, order: Result, items: list[Result]) -> Result:
    """What other options for these items would cost, or why they cannot be had."""
    if not items:
        return {"error": "say_which_items", "detail": "Nothing was handed over. Call this again with `items`."}
    vague = any(not i["new_options"] for i in items)
    swaps = _find_swaps(conn, order, items)
    if isinstance(swaps, dict):
        if swaps["error"] == "item_not_in_order":
            return swaps
        if swaps["error"] == "option_not_available" and not vague:
            return {**swaps, "detail": (
                "Not in stock, so nothing was handed over: a human cannot do it either. If the customer said what they want in that "
                "case, such as cancelling the order, do that now. Otherwise tell them, name the closest versions that are in "
                "stock, and say what else is possible: keep the order, or cancel the whole order if they no longer need it.")}
        asked = {i["item_id"] for i in items}
        return {"error": "say_which_version" if vague else swaps["error"], "detail": (
            "Nothing was handed over. If the customer's words fit exactly one of the versions in stock, such as the cheapest or "
            "an item id they gave, call this again with its options. Otherwise ask them."),
            "in_stock": {i["item_id"]: [{k: v[k] for k in ("item_id", "options", "price")} for v in _in_stock(conn, i)]
                         for i in order["items"] if i["item_id"] in asked}}
    difference = round(sum(new["price"] - old["price"] for old, new in swaps), 2)
    return {
        "in_stock_now": [f"{_describe(old)}, for {_describe(new)}" for old, new in swaps],
        "customer_pays" if difference > 0 else "customer_gets_back": abs(difference),
        "gift_cards_afterwards": {m["name"]: round(m["limit"] - difference, 2)
                                  for m in payment_methods(conn, customer_id).values() if m["limit"] is not None},
        "detail": "Handed over, not done yet. Tell the customer the price difference and answer what they asked about it.",
    }
