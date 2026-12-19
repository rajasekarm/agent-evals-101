"""Load the tau-bench retail store into SQLite.

    python scripts/load_data.py

Reads data/tau_retail/db.json (500 users, 50 products, 1,000 orders) and
writes flat tables to data/store.db. No network or login needed.
Safe to re-run: it rebuilds the store tables from scratch, which is also how
evals reset the store between runs.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from customer_support_agent import db  # noqa: E402


def main() -> None:
    Path(db.db_path()).parent.mkdir(parents=True, exist_ok=True)
    conn = db.connect()
    counts = db.load_store(conn)
    for table, n in counts.items():
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
        print(f"{table}: {n} rows, columns: {', '.join(cols)}")

    print("\nOne order per status, to try with scripts/ask.py:")
    for row in conn.execute(
        "SELECT status, MIN(order_id) AS order_id, user_id FROM orders GROUP BY status"
    ):
        print(f"  {row['status']:<10} {row['order_id']}  --customer {row['user_id']}")
    print(f"\nWrote {db.db_path()}")


if __name__ == "__main__":
    main()
