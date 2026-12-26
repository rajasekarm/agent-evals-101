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
