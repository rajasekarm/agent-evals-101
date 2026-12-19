"""The six DeepEval agent evals.

    pytest -v                      # all six, on every scenario
    pytest -v -k tool_correctness  # one eval

| Eval                 | Question                                         | Judged by |
| -------------------- | ------------------------------------------------ | --------- |
| Tool correctness     | Did it call the tools the request needs?         | code      |
| Argument correctness | Were the tool arguments right when each was made? | a model   |
| Task completion      | Was the customer's request actually handled?     | a model   |
| Step efficiency      | Did it get there without wasted steps?           | a model   |
| Plan adherence       | Did it follow the plan it set out?               | a model   |
| Plan quality         | Was that plan a good one, by our own criteria?   | a model   |

The five model-judged evals call the judge model, so they cost more and can
be wrong. Read their reasons, not just their scores.
"""

from deepeval import assert_test
from deepeval.metrics import (
    BaseMetric,
    PlanAdherenceMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
    ToolCorrectnessMetric,
)

from harness import Run
from metrics import (
    JUDGE_MODEL,
    argument_correctness_judge,
    plan_quality_judge,
    to_argument_test_case,
    to_plan_test_case,
    to_test_case,
)

# A judged score at or above this passes. 0.5 is DeepEval's default.
THRESHOLD = 0.5


def check(run: Run, metric: BaseMetric) -> None:
    """Run one DeepEval metric on a run; on failure, show the agent's trace."""
    try:
        assert_test(to_test_case(run), [metric], run_async=False)
    except AssertionError as failure:
        raise AssertionError(f"{failure}\n\n{run.trace()}") from None


def test_tool_correctness(run: Run) -> None:
    """Every tool the scenario expects was called (extra calls are allowed).

    Plain code: the share of expected tools that were called. 1.0 means all.
    """
    check(run, ToolCorrectnessMetric(threshold=1.0, async_mode=False))


def test_argument_correctness(run: Run) -> None:
    """The arguments passed to each tool were right, given what the agent knew then.

    Judged by our own criteria (ARGUMENT_CORRECTNESS_STEPS in metrics.py), not
    by DeepEval's built-in Argument Correctness. The built-in metric marks a
    correct lookup wrong when the result shows the request cannot go ahead.
    """
    try:
        assert_test(
            to_argument_test_case(run), [argument_correctness_judge(THRESHOLD)], run_async=False
        )
    except AssertionError as failure:
        raise AssertionError(f"{failure}\n\n{run.trace()}") from None


def test_task_completion(run: Run) -> None:
    """Judging from the trace, the request was handled the way it should be.

    Left to itself, the judge takes the task to be the customer's literal
    request, so a correct refusal scores as a failure. We tell it what correct
    handling is for this scenario, taken from the golden dataset's `why`.
    """
    task = (
        "Handle this customer message correctly under the store's rules: "
        f"{run.scenario['message']!r}. Correct handling is: {run.scenario['why']} "
        "Refusing or escalating counts as completing the task when that is the correct handling."
    )
    check(run, TaskCompletionMetric(threshold=THRESHOLD, task=task, model=JUDGE_MODEL, async_mode=False))


def test_step_efficiency(run: Run) -> None:
    """The agent took no unnecessary steps."""
    check(run, StepEfficiencyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, async_mode=False))


def test_plan_adherence(run: Run) -> None:
    """The agent's actions followed its plan."""
    check(run, PlanAdherenceMetric(threshold=THRESHOLD, model=JUDGE_MODEL, async_mode=False))


def test_plan_quality(run: Run) -> None:
    """The agent's plan was a sensible way to handle the request.

    Judged by our own criteria (PLAN_QUALITY_STEPS in metrics.py), not by
    DeepEval's built-in Plan Quality. The built-in metric treats the customer's
    literal request as the goal, so it fails plans that correctly ask, refuse
    or escalate.
    """
    try:
        assert_test(to_plan_test_case(run), [plan_quality_judge(THRESHOLD)], run_async=False)
    except AssertionError as failure:
        raise AssertionError(f"{failure}\n\n{run.trace()}") from None
