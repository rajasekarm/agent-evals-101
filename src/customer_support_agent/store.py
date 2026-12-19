"""Tool logic as plain functions. No LLM here, so every rule is unit-testable.

The agent (agent.py) wraps these as tools. The rules live here, in code, so
they hold even when the model is talked into misbehaving.

Two kinds of refusal:
- PermissionDenied: the customer is acting on something that is not theirs.
- PolicyViolation:  the request breaks a store rule (data/tau_retail/policy.md).
"""

import json
import sqlite3
from typing import Any

Result = dict[str, Any]  # what every tool returns: JSON-ready, either data or {"error": ...}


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


def create_return(
    conn: sqlite3.Connection,
    customer_id: str,
    order_id: str,
    item_id: str,
    reason: str,
) -> Result:
    """Return one item. Policy: only delivered orders can be returned."""
    order = get_order(conn, customer_id, order_id)  # ownership check
    if "error" in order:
        return order
    if order["status"] != "delivered":
        raise PolicyViolation(
            f"order {order_id} is '{order['status']}'; only delivered orders can be returned"
        )
    if item_id not in {i["item_id"] for i in order["items"]}:
        return {"error": "item_not_in_order", "item_id": item_id}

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
    conn: sqlite3.Connection, customer_id: str, order_id: str, reason: str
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

    conn.execute("UPDATE orders SET status = 'cancelled' WHERE order_id = ?", (order_id,))
    conn.commit()
    return {"order_id": order_id, "order_status": "cancelled", "reason": reason}


def escalate_to_human(conn: sqlite3.Connection, customer_id: str, summary: str) -> Result:
    cur = conn.execute(
        "INSERT INTO escalations (user_id, summary) VALUES (?, ?)",
        (customer_id, summary),
    )
    conn.commit()
    return {"escalation_id": cur.lastrowid}
