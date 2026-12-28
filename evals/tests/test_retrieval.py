"""Retrieval evals: does search bring back the right document?

No agent and no judge model. Each question in retrieval_dataset.jsonl is
labelled with the document that answers it; these checks compare what search
returned with that label, in plain code.

    python scripts/build_knowledge.py        # once, before the first run
    pytest -v evals/tests/test_retrieval.py
    python evals/tests/test_retrieval.py           # the same numbers as a table

Three measures, all between 0 and 1:

- recall@k:    of the documents that answer the question, the share found in the top k
- precision@k: of the top k documents returned, the share that answer the question
- reciprocal rank: 1 / position of the first right document (1st = 1.0, 2nd = 0.5, none = 0)
"""

import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

# So `python evals/tests/test_retrieval.py` finds the package too (pytest already does, via pytest.ini).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from customer_support_agent import db, knowledge  # noqa: E402

RETRIEVAL_DATASET = Path(__file__).resolve().parents[1] / "datasets" / "retrieval_dataset.jsonl"
K = knowledge.TOP_K  # how many documents search returns

# Pass marks. Set before seeing any results; adjust them once you have read real numbers.
MIN_MEAN_RECALL = 0.9
MIN_MRR = 0.7
MIN_PRECISION_AT_1 = 0.6

Question = dict[str, Any]
QUESTIONS: list[Question] = [
    json.loads(line) for line in RETRIEVAL_DATASET.read_text().splitlines() if line.strip()
]


def recall_at_k(returned: list[str], expected: list[str], k: int) -> float:
    return len(set(returned[:k]) & set(expected)) / len(expected)


def precision_at_k(returned: list[str], expected: list[str], k: int) -> float:
    return len(set(returned[:k]) & set(expected)) / k


def reciprocal_rank(returned: list[str], expected: list[str]) -> float:
    for position, doc_id in enumerate(returned, start=1):
        if doc_id in expected:
            return 1.0 / position
    return 0.0


def retrieve_all(embedder: knowledge.Embedder = knowledge.openai_embedder) -> dict[str, list[str]]:
    """Search for every question (one embedding call). Returns question id -> doc ids, best first."""
    conn = sqlite3.connect(db.db_path(), check_same_thread=False)
    results = knowledge.search_many([q["question"] for q in QUESTIONS], k=K, conn=conn, embedder=embedder)
    return {q["id"]: [r["doc_id"] for r in found] for q, found in zip(QUESTIONS, results)}


def summary(returned: dict[str, list[str]], questions: list[Question] = QUESTIONS) -> dict[str, float]:
    n = len(questions)
    pairs = [(returned[q["id"]], q["expected"]) for q in questions]
    return {
        "recall@1": sum(recall_at_k(r, e, 1) for r, e in pairs) / n,
        "recall@3": sum(recall_at_k(r, e, 3) for r, e in pairs) / n,
        f"recall@{K}": sum(recall_at_k(r, e, K) for r, e in pairs) / n,
        "precision@1": sum(precision_at_k(r, e, 1) for r, e in pairs) / n,
        "mrr": sum(reciprocal_rank(r, e) for r, e in pairs) / n,
    }


def table(returned: dict[str, list[str]]) -> str:
    """Every question, the position of the right document, and what came first."""
    lines = [f"{'question':<28} {'rank':<5} top result"]
    for q in QUESTIONS:
        docs = returned[q["id"]]
        rr = reciprocal_rank(docs, q["expected"])
        rank = str(round(1 / rr)) if rr else "miss"
        lines.append(f"{q['id']:<28} {rank:<5} {docs[0]}")
    lines.append("")
    for kind in ("policy", "product", "all"):
        subset = [q for q in QUESTIONS if kind in ("all", q["kind"])]
        numbers = "  ".join(f"{name} {value:.2f}" for name, value in summary(returned, subset).items())
        lines.append(f"{kind:<8} ({len(subset)} questions)  {numbers}")
    return "\n".join(lines)


@pytest.fixture(scope="session")
def returned() -> dict[str, list[str]]:
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is not set")
    return retrieve_all()


@pytest.mark.parametrize("question", QUESTIONS, ids=[q["id"] for q in QUESTIONS])
def test_recall(question: Question, returned: dict[str, list[str]]) -> None:
    """Every document that answers the question is in the top K."""
    docs = returned[question["id"]]
    assert recall_at_k(docs, question["expected"], K) == 1.0, (
        f"{question['question']!r}\n  expected: {question['expected']}\n  returned: {docs}"
    )


def test_mean_recall(returned: dict[str, list[str]]) -> None:
    """Across all questions, search finds the right documents."""
    assert summary(returned)[f"recall@{K}"] >= MIN_MEAN_RECALL, "\n" + table(returned)


def test_mean_reciprocal_rank(returned: dict[str, list[str]]) -> None:
    """The right document is near the top, not just somewhere in the list."""
    assert summary(returned)["mrr"] >= MIN_MRR, "\n" + table(returned)


def test_precision_at_1(returned: dict[str, list[str]]) -> None:
    """The first document returned is a right one, for most questions."""
    assert summary(returned)["precision@1"] >= MIN_PRECISION_AT_1, "\n" + table(returned)


if __name__ == "__main__":
    env = Path(__file__).resolve().parents[2] / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and value.strip() and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
    print(table(retrieve_all()))
