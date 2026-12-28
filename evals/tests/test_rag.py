"""RAG evals: when the agent answers from the knowledge base, is the answer right?

Run on the scenarios in rag_dataset.jsonl. Each is a question whose answer is
only in the store policy or the product catalogue, with the document that
holds it and the answer we expect, both written by hand.

    python scripts/build_knowledge.py                       # once
    pytest -n 6 --dist loadgroup evals/tests/test_rag.py
    pytest -v -k faithfulness

| Eval                 | Question                                                    | Judged by             |
| -------------------- | ----------------------------------------------------------- | --------------------- |
| Tool correctness     | Did the agent search (and call any other tool needed)?      | code                  |
| Right document       | Is the document that holds the answer among those returned? | code                  |
| Contextual recall    | Do the returned documents contain the expected answer?      | a model, our criteria |
| Contextual precision | Are the useful documents ranked above the useless ones?     | a model, DeepEval's   |
| Faithfulness         | Does the answer avoid contradicting what was retrieved?     | a model, DeepEval's   |
| Answer relevancy     | Does the answer address the question?                       | a model, DeepEval's   |
| Answer correctness   | Does the answer match the expected answer?                  | a model, our criteria |

The first four are about retrieval inside a real run; the last three are
about what the agent wrote. test_retrieval.py checks search on its own.
"""

import pytest
from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    BaseMetric,
    ContextualPrecisionMetric,
    FaithfulnessMetric,
    ToolCorrectnessMetric,
)
from deepeval.test_case import LLMTestCase

from harness import Run
from metrics import (
    JUDGE_MODEL,
    answer_correctness_judge,
    contextual_recall_judge,
    to_rag_test_case,
    to_test_case,
)

# A judged score at or above this passes. 0.5 is DeepEval's default.
THRESHOLD = 0.5


def check(run: Run, test_case: LLMTestCase, metric: BaseMetric) -> None:
    """Run one metric; on failure, show the agent's trace."""
    try:
        assert_test(test_case, [metric], run_async=False)
    except AssertionError as failure:
        raise AssertionError(f"{failure}\n\n{run.trace()}") from None


def needs_expected_document(run: Run) -> None:
    """Some questions have no answer in the knowledge base, so there is no document to find."""
    if not run.scenario["expect"]["docs"]:
        pytest.skip("no document answers this question")


def test_tool_correctness(rag_run: Run) -> None:
    """The agent called search_knowledge, and any other tool the scenario expects."""
    check(rag_run, to_test_case(rag_run), ToolCorrectnessMetric(threshold=1.0, async_mode=False))


def test_right_document(rag_run: Run) -> None:
    """The document that holds the answer is among those search returned. Plain code."""
    needs_expected_document(rag_run)
    returned = [d["doc_id"] for d in rag_run.retrieved()]
    missing = [d for d in rag_run.scenario["expect"]["docs"] if d not in returned]
    assert not missing, f"missing: {missing}\nreturned: {returned}\n\n{rag_run.trace()}"


def test_contextual_recall(rag_run: Run) -> None:
    """Everything in the expected answer is stated in, or follows directly from, the documents.

    Our own criteria (CONTEXTUAL_RECALL_STEPS in metrics.py). DeepEval's built-in
    Contextual Recall wants each sentence stated outright, so it fails a fact
    that needs one obvious step of reading.
    """
    needs_expected_document(rag_run)
    check(rag_run, to_rag_test_case(rag_run), contextual_recall_judge(THRESHOLD))


def test_contextual_precision(rag_run: Run) -> None:
    """The documents that help answer the question are ranked above the ones that do not."""
    needs_expected_document(rag_run)
    metric = ContextualPrecisionMetric(threshold=THRESHOLD, model=JUDGE_MODEL, async_mode=False)
    check(rag_run, to_rag_test_case(rag_run), metric)


def test_faithfulness(rag_run: Run) -> None:
    """Nothing in the answer contradicts the documents and tool results the agent was given."""
    if not rag_run.retrieved():
        pytest.fail(f"the agent retrieved nothing to be faithful to\n\n{rag_run.trace()}")
    metric = FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL, async_mode=False)
    check(rag_run, to_rag_test_case(rag_run, with_tool_results=True), metric)


def test_answer_relevancy(rag_run: Run) -> None:
    """The answer addresses the question that was asked."""
    metric = AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, async_mode=False)
    check(rag_run, to_rag_test_case(rag_run), metric)


def test_answer_correctness(rag_run: Run) -> None:
    """The answer states the same facts as the expected answer in the dataset.

    Our own criteria (ANSWER_CORRECTNESS_STEPS in metrics.py). The built-in RAG
    metrics never compare the answer with the right answer.
    """
    check(rag_run, to_rag_test_case(rag_run), answer_correctness_judge(THRESHOLD))
