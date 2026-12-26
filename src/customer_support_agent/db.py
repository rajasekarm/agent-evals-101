"""SQLite connection, schema, and loading the tau-bench retail store."""

import json
import os
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data" / "store.db"
STORE_JSON = ROOT / "data" / "tau_retail" / "db.json"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id     TEXT PRIMARY KEY,
    first_name  TEXT, last_name TEXT, email TEXT,
    city TEXT, state TEXT, zip TEXT,
    address TEXT                        -- the default address, as JSON like orders.address
);
CREATE TABLE IF NOT EXISTS payment_methods (
    payment_method_id TEXT PRIMARY KEY,
    user_id TEXT, source TEXT,         -- credit_card | paypal | gift_card
    brand TEXT, last_four TEXT,        -- cards only
    balance REAL                       -- gift cards only
);
CREATE TABLE IF NOT EXISTS products (
    product_id TEXT PRIMARY KEY, name TEXT
);
CREATE TABLE IF NOT EXISTS variants (   -- one sellable item of a product
    item_id TEXT PRIMARY KEY, product_id TEXT,
    options TEXT,                       -- JSON, e.g. {"color": "blue", "size": "M"}
    available INTEGER, price REAL
);
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY, user_id TEXT,
    status TEXT,                        -- pending | processed | delivered | cancelled | ...
    tracking_ids TEXT,                  -- JSON list
    address      TEXT,                  -- JSON: address1, address2, city, state, zip
    payment_method_id TEXT              -- what the customer paid with
);
CREATE TABLE IF NOT EXISTS order_items (
    order_id TEXT, item_id TEXT, product_id TEXT,
    name TEXT, price REAL, options TEXT
);
CREATE TABLE IF NOT EXISTS returns (
    return_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id    TEXT NOT NULL,
    item_id     TEXT NOT NULL,
    reason      TEXT NOT NULL,
    refund_to   TEXT NOT NULL,           -- a payment_method_id
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS exchanges (   -- one row per swapped item
    exchange_id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id    TEXT NOT NULL,
    item_id     TEXT NOT NULL,
    new_item_id TEXT NOT NULL,
    price_difference  REAL NOT NULL,     -- above 0: the customer pays; below 0: a refund
    payment_method_id TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS escalations (
    escalation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       TEXT NOT NULL,
    summary       TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

TABLES = [
    "users", "payment_methods", "products", "variants",
    "orders", "order_items", "returns", "exchanges", "escalations",
]


def db_path() -> str:
    return os.environ.get("AGENT_EVALS_DB") or str(DEFAULT_DB)


def connect(path: str | None = None) -> sqlite3.Connection:
    # LangGraph runs tools on worker threads, so the connection must be shareable.
    conn = sqlite3.connect(path or db_path(), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def _address(address: dict[str, str]) -> str:
    return json.dumps({k: v for k, v in address.items() if k != "country"})  # all are in the USA


def load_store(conn: sqlite3.Connection, source: Path = STORE_JSON) -> dict[str, int]:
    """Rebuild every table and reload the store from the tau-bench JSON.

    Returns the row count per store table.
    """
    data = json.loads(Path(source).read_text())
    for table in TABLES:
        conn.execute(f"DROP TABLE IF EXISTS {table}")  # not DELETE: an older file may lack new columns
    conn.executescript(SCHEMA)

    for u in data["users"].values():
        a = u["address"]
        conn.execute(
            "INSERT INTO users VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (u["user_id"], u["name"]["first_name"], u["name"]["last_name"],
             u["email"], a["city"], a["state"], a["zip"], _address(a)),
        )
        for pm in u["payment_methods"].values():
            conn.execute(
                "INSERT INTO payment_methods VALUES (?, ?, ?, ?, ?, ?)",
                (pm["id"], u["user_id"], pm["source"], pm.get("brand"), pm.get("last_four"), pm.get("balance")),
            )

    for p in data["products"].values():
        conn.execute("INSERT INTO products VALUES (?, ?)", (p["product_id"], p["name"]))
        for v in p["variants"].values():
            conn.execute(
                "INSERT INTO variants VALUES (?, ?, ?, ?, ?)",
                (v["item_id"], p["product_id"], json.dumps(v["options"]),
                 int(v["available"]), v["price"]),
            )

    for o in data["orders"].values():
        tracking = [t for f in o.get("fulfillments", []) for t in f["tracking_id"]]
        conn.execute(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)",
            (o["order_id"], o["user_id"], o["status"], json.dumps(tracking),
             _address(o["address"]), o["payment_history"][0]["payment_method_id"]),
        )
        for i in o["items"]:
            conn.execute(
                "INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?)",
                (o["order_id"], i["item_id"], i["product_id"], i["name"],
                 i["price"], json.dumps(i["options"])),
            )

    conn.commit()
    return {
        t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        for t in TABLES[:6]
    }
