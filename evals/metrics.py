"""Turn an agent run into what DeepEval's agent metrics read.

DeepEval's six agent metrics need two things:

- a test case: the customer's message, the agent's answer, the tools it
  called and the tools we expected;
- a trace: every step of the run. The four trajectory metrics (task
  completion, step efficiency, plan adherence, plan quality) hand this trace
  to a judge model.

We build the trace ourselves from the run (see Run.trace_dict), so what the
judge sees is exactly what you can print and read.
"""

import os
from typing import Any

from deepeval.test_case import LLMTestCase, ToolCall

from harness import Run

# The model that judges. Unset means DeepEval's default.
JUDGE_MODEL = os.environ.get("JUDGE_MODEL") or None


def tool_outputs(run: Run) -> list[Any]:
    """Each tool call's result, in call order."""
    return [step["output"] for step in run.trace_dict()["steps"] if step["type"] == "tool_result"]


def to_test_case(run: Run) -> LLMTestCase:
    outputs = tool_outputs(run)
    test_case = LLMTestCase(
        name=run.scenario["id"],
        input=run.scenario["message"],
        actual_output=run.answer,
        tools_called=[
            ToolCall(name=name, input_parameters=args, output=outputs[i] if i < len(outputs) else None)
            for i, (name, args) in enumerate(run.tools_called)
        ],
        expected_tools=[ToolCall(name=name) for name in run.scenario["expect"]["tools"]],
    )
    # DeepEval normally fills this in from its own tracing. Setting it directly
    # keeps the trace visible and under our control.
    test_case._trace_dict = run.trace_dict()  # pyright: ignore[reportPrivateUsage]
    return test_case
