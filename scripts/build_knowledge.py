"""Build the knowledge base: embed the store policy and product catalogue.

    python scripts/build_knowledge.py

Writes the `knowledge` table into data/store.db. Run it once, and again if
the policy or the products change. It calls the OpenAI embeddings API, so it
needs OPENAI_API_KEY; the cost is a fraction of a cent.
"""

import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Read .env so the script works without exporting variables first.
env = ROOT / ".env"
if env.exists():
    for line in env.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and value.strip() and not key.strip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))

from customer_support_agent import db, knowledge  # noqa: E402

SAMPLE_QUESTIONS = [
    "Can I return an order that is still pending?",
    "Does the pet bed come in a large size?",
    "How long does a refund take after cancelling?",
]


def main() -> None:
    conn = sqlite3.connect(db.db_path(), check_same_thread=False)
    count = knowledge.build(conn)
    backend = "sqlite-vec extension" if knowledge.load_vector_extension(conn) else "plain Python (sqlite-vec did not load)"
    print(f"Stored {count} documents in {db.db_path()}")
    print(f"Embedding model: {knowledge.EMBEDDING_MODEL}")
    print(f"Search runs on: {backend}\n")

    for question, results in zip(SAMPLE_QUESTIONS, knowledge.search_many(SAMPLE_QUESTIONS, k=3, conn=conn)):
        print(question)
        for r in results:
            print(f"  {r['score']:.3f}  {r['doc_id']}")
        print()


if __name__ == "__main__":
    main()
