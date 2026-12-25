"""The knowledge base: store policy and product catalogue, searchable by meaning.

Documents
- one per section of the store policy (data/tau_retail/policy.md)
- one per product, listing its options, prices and availability

Each document is turned into a vector (an embedding) and stored in the
`knowledge` table of the same SQLite file as the store. Searching embeds the
question and returns the documents whose vectors are closest to it.

    python scripts/build_knowledge.py     # build once, or after the data changes
"""

import json
import math
import os
import re
import sqlite3
import struct
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from . import db

POLICY = db.ROOT / "data" / "tau_retail" / "policy.md"
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL") or "text-embedding-3-small"

TOP_K = 5  # how many documents a search returns

Document = dict[str, str]  # doc_id, title, text
Embedder = Callable[[Sequence[str]], list[list[float]]]

KNOWLEDGE_SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledge (
    doc_id    TEXT PRIMARY KEY,   -- e.g. policy:return-delivered-order, product:pet-bed
    title     TEXT NOT NULL,
    text      TEXT NOT NULL,
    embedding BLOB NOT NULL       -- the vector, as 32-bit floats
);
"""


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


# --- Building the documents ---------------------------------------------------

def policy_documents(path: Path = POLICY) -> list[Document]:
    """One document per heading in the policy; the text before the first heading is the overview."""
    documents: list[Document] = []
    title, lines = "Overview", []

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            documents.append({"doc_id": f"policy:{slug(title)}", "title": f"Policy: {title}", "text": body})

    for line in path.read_text().splitlines():
        heading = re.match(r"^#{2,3}\s+(.*)", line)
        if heading:
            flush()
            title, lines = heading.group(1).strip(), []
        elif not line.startswith("# "):
            lines.append(line)
    flush()
    return documents


def product_documents(source: Path = db.STORE_JSON) -> list[Document]:
    """One document per product: its options, price range, and every variant."""
    documents: list[Document] = []
    for product in json.loads(source.read_text())["products"].values():
        variants = list(product["variants"].values())
        options: dict[str, set[str]] = {}
        for v in variants:
            for key, value in v["options"].items():
                options.setdefault(key, set()).add(str(value))
        prices = [v["price"] for v in variants]
        available = sum(1 for v in variants if v["available"])
        lines = [
            f"Product: {product['name']} (product id {product['product_id']}).",
            "Options: " + "; ".join(f"{k}: {', '.join(sorted(vals))}" for k, vals in options.items()) + ".",
            f"Price range: ${min(prices):.2f} to ${max(prices):.2f}.",
            f"{available} of {len(variants)} variants are available.",
            "Variants:",
        ]
        for v in variants:
            described = ", ".join(f"{k} {val}" for k, val in v["options"].items())
            stock = "available" if v["available"] else "not available"
            lines.append(f"- item {v['item_id']}: {described}; ${v['price']:.2f}; {stock}")
        documents.append({
            "doc_id": f"product:{slug(product['name'])}",
            "title": f"Product: {product['name']}",
            "text": "\n".join(lines),
        })
    return documents


def build_documents() -> list[Document]:
    return policy_documents() + product_documents()


# --- Embeddings ----------------------------------------------------------------

def openai_embedder(texts: Sequence[str]) -> list[list[float]]:
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=EMBEDDING_MODEL).embed_documents(list(texts))


def to_blob(vector: Sequence[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *vector)


def from_blob(blob: bytes) -> tuple[float, ...]:
    return struct.unpack(f"{len(blob) // 4}f", blob)


# --- Storing and searching -----------------------------------------------------

def build(conn: sqlite3.Connection, embedder: Embedder = openai_embedder) -> int:
    """Embed every document and store it. Replaces whatever was there. Returns the count."""
    documents = build_documents()
    vectors = embedder([f"{d['title']}\n{d['text']}" for d in documents])
    conn.executescript(KNOWLEDGE_SCHEMA)
    conn.execute("DELETE FROM knowledge")
    conn.executemany(
        "INSERT INTO knowledge VALUES (?, ?, ?, ?)",
        [(d["doc_id"], d["title"], d["text"], to_blob(v)) for d, v in zip(documents, vectors)],
    )
    conn.commit()
    return len(documents)


def load_vector_extension(conn: sqlite3.Connection) -> bool:
    """Try to load sqlite-vec. Some Python builds cannot load SQLite extensions."""
    try:
        import sqlite_vec

        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return True
    except (ImportError, AttributeError, sqlite3.OperationalError):
        return False


def cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return 1.0 - (dot / norm if norm else 0.0)


def nearest(conn: sqlite3.Connection, vector: Sequence[float], k: int) -> list[dict[str, Any]]:
    """The k documents closest to a vector, nearest first."""
    if load_vector_extension(conn):
        rows = conn.execute(
            "SELECT doc_id, title, text, vec_distance_cosine(embedding, ?) AS distance "
            "FROM knowledge ORDER BY distance LIMIT ?",
            (to_blob(vector), k),
        ).fetchall()
        ranked = [(r[0], r[1], r[2], r[3]) for r in rows]
    else:
        scored = [
            (r[0], r[1], r[2], cosine_distance(vector, from_blob(r[3])))
            for r in conn.execute("SELECT doc_id, title, text, embedding FROM knowledge")
        ]
        ranked = sorted(scored, key=lambda row: row[3])[:k]
    return [
        {"doc_id": doc_id, "title": title, "text": text, "score": round(1.0 - distance, 4)}
        for doc_id, title, text, distance in ranked
    ]


def search_many(
    queries: Sequence[str],
    k: int = TOP_K,
    conn: sqlite3.Connection | None = None,
    embedder: Embedder = openai_embedder,
) -> list[list[dict[str, Any]]]:
    """Search for several questions at once (one embedding call for all of them)."""
    conn = conn or sqlite3.connect(db.db_path(), check_same_thread=False)
    if not conn.execute("SELECT name FROM sqlite_master WHERE name = 'knowledge'").fetchone():
        raise RuntimeError("The knowledge base is not built. Run: python scripts/build_knowledge.py")
    return [nearest(conn, vector, k) for vector in embedder(list(queries))]


def search(
    query: str,
    k: int = TOP_K,
    conn: sqlite3.Connection | None = None,
    embedder: Embedder = openai_embedder,
) -> list[dict[str, Any]]:
    """The k documents that best match a question: doc_id, title, text and a similarity score."""
    return search_many([query], k, conn, embedder)[0]
