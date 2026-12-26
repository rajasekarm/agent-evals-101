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
    return {
        "order_id": order["order_id"],
        "status": order["status"],
        "tracking_ids": json.loads(order["tracking_ids"]),
        "items": [{**dict(i), "options": json.loads(i["options"])} for i in items],
    }


def list_orders(conn: sqlite3.Connection, customer_id: str) -> Result:
    """The customer's own orders. The store keeps no order dates, so there is no newest first."""
    rows = conn.execute(
        "SELECT o.order_id, o.status, i.name FROM orders o JOIN order_items i USING (order_id) "
        "WHERE o.user_id = ? ORDER BY o.order_id, i.rowid",
        (customer_id,),
    ).fetchall()
    orders: dict[str, Result] = {}
    for r in rows:
        order = orders.setdefault(r["order_id"], {"order_id": r["order_id"], "status": r["status"], "items": []})
        order["items"].append(r["name"])
    return {"orders": list(orders.values())}


def _describe(item: Result) -> str:
    options = ", ".join(f"{k} {v}" for k, v in item["options"].items())
    return f"{item['name']} ({options}), ${item['price']:.2f}" if options else f"{item['name']}, ${item['price']:.2f}"


def create_return(
    conn: sqlite3.Connection,
    customer_id: str,
    order_id: str,
    item_id: str,
    reason: str,
    confirmed: Confirmed = _never,
) -> Result:
    """Return one item. Policy: only delivered orders can be returned.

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
    summary = f"Return 1 item from order {order_id}: {_describe(matching[0])}."
    if not confirmed(summary):
        return {"confirmation_needed": summary}

    cur = conn.execute(
        "INSERT INTO returns (order_id, item_id, reason) VALUES (?, ?, ?)",
        (order_id, item_id, reason),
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
    if not items:
        return {"error": "no_items", "detail": "Name at least one item to exchange."}
    in_order = Counter(i["item_id"] for i in order["items"])
    for item_id, count in Counter(i["item_id"] for i in items).items():
        if count > in_order[item_id]:
            return {"error": "item_not_in_order", "item_id": item_id}

    swaps: list[tuple[Result, Result]] = []
    for wanted in items:
        old = next(i for i in order["items"] if i["item_id"] == wanted["item_id"])
        variants = [
            {**dict(v), "name": old["name"], "options": json.loads(v["options"])}
            for v in conn.execute(
                "SELECT item_id, options, price FROM variants WHERE product_id = ? AND available = 1 AND item_id != ? "
                "ORDER BY item_id", (old["product_id"], old["item_id"]))
        ]
        asked = {k.strip().lower(): str(v).strip().lower() for k, v in wanted["new_options"].items()}
        target = {**{k.lower(): v.lower() for k, v in old["options"].items()}, **asked}
        new = next((v for v in variants if {k.lower(): o.lower() for k, o in v["options"].items()} == target), None)
        if new is None:
            return {
                "error": "option_not_available",
                "detail": "No other version of this product with exactly these options is in stock. "
                          "Tell the customer what is, closest first, and let them choose.",
                "wanted": target,
                "available": [{"options": v["options"], "price": v["price"]} for v in variants],
            }
        swaps.append((old, new))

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


def _one_line(address: Result) -> str:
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
    if not (new["address1"] and new["city"] and re.fullmatch("[A-Z]{2}", new["state"])
            and re.fullmatch(r"\d{5}(-\d{4})?", new["zip"])):
        return {
            "error": "invalid_address",
            "detail": "A US address is needed: street, city, two-letter state and zip code. Ask for what is missing.",
        }
    old = json.loads(conn.execute("SELECT address FROM orders WHERE order_id = ?", (order_id,)).fetchone()[0])
    if new == old:
        return {"error": "address_unchanged", "detail": "The order is already going to this address."}
    summary = f"Ship order {order_id} to {_one_line(new)} instead of {_one_line(old)}."
    if not confirmed(summary):
        return {"confirmation_needed": summary}

    conn.execute("UPDATE orders SET address = ? WHERE order_id = ?", (json.dumps(new), order_id))
    conn.commit()
    return {"order_id": order_id, "order_status": "pending", "shipping_address": _one_line(new)}


def escalate_to_human(conn: sqlite3.Connection, customer_id: str, summary: str) -> Result:
    cur = conn.execute(
        "INSERT INTO escalations (user_id, summary) VALUES (?, ?)",
        (customer_id, summary),
    )
    conn.commit()
    return {"escalation_id": cur.lastrowid}
