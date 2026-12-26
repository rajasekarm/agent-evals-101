"""The same support agent, with DSPy's ReAct loop in place of LangChain's `create_agent`.

    AGENT_FRAMEWORK=dspy python scripts/ask.py --customer noah_brown_6181 "..."

Only the loop differs: the planner, the instructions, the tools, the model and the
check for the customer's yes are shared with the LangChain version.

In DSPy you declare what goes in and what comes out (a signature), and DSPy writes
the prompt around it. ReAct then repeats: think, call a tool, read the result, until
the model calls DSPy's own `submit` tool with the reply.

Conversations stay LangChain messages on the outside, so confirm.py and every eval
read both versions the same way.
"""

from typing import Any

import dspy
from dspy import lm15
from dspy.adapters.types.tool import ToolCallResults, ToolCalls
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.prebuilt import ToolNode

THOUGHT = "next_thought"  # ReAct's note to itself: kept on the message, but never in the text a customer sees


class SupportReply(dspy.Signature):
    """The docstring of a signature is its instructions; `answer` replaces it with prompts/system.md."""

    customer_message: str = dspy.InputField()
    plan: str = dspy.InputField(
        desc="Follow this plan. If a tool result shows the plan cannot work, stop following it and "
             "handle the situation as your instructions say.")
    reply: str = dspy.OutputField(desc="Your reply to the customer.")


class LangChainEngine:
    """Lets DSPy call the LangChain model the other version uses.

    So both send requests with the same client and settings, and token counts, tracing
    and the scripted model in the tests work for both.
    """

    supports_function_calling = True

    def __init__(self, model: BaseChatModel):
        self.model = model

    def complete(self, request: lm15.Request) -> lm15.Response:
        tools = [{"type": "function", "function": {
            "name": t.name, "description": t.description, "parameters": t.parameters,
        }} for t in request.tools if isinstance(t, lm15.FunctionTool)]
        options: dict[str, Any] = {}
        if choice := request.config.tool_choice:
            options["tool_choice"] = choice.allowed[0] if choice.allowed else choice.mode
            if choice.parallel is not None:
                options["parallel_tool_calls"] = choice.parallel
        reply = self.model.bind_tools(tools, **options).invoke(_to_langchain(request))
        parts: list[Any] = [lm15.TextPart(reply.text)] if reply.text else []
        parts += [lm15.ToolCallPart(id=c["id"] or "", name=c["name"], input=c["args"]) for c in reply.tool_calls]
        return lm15.Response(
            id=reply.id, model=request.model, message=lm15.Message.assistant(parts or ""),
            finish_reason="tool_call" if reply.tool_calls else "stop", usage=lm15.Usage())


def _to_langchain(request: lm15.Request) -> list[BaseMessage]:
    messages: list[BaseMessage] = [SystemMessage(str(request.system))]
    for m in request.messages:
        text = "\n".join(p.text for p in m.parts_of(lm15.TextPart))
        if m.role == "tool":
            for p in m.parts_of(lm15.ToolResultPart):
                result = "\n".join(c.text for c in p.content if isinstance(c, lm15.TextPart))
                messages.append(ToolMessage(result, tool_call_id=p.id, name=p.name))
        elif m.role == "assistant":
            calls = [{"name": p.name, "args": dict(p.input), "id": p.id} for p in m.parts_of(lm15.ToolCallPart)]
            messages.append(AIMessage(text, tool_calls=calls))
        else:
            messages.append(HumanMessage(text))
    return messages


def _event(calls: list[Any], results: list[str], thought: str = "") -> dict[str, Any]:
    """One round of ReAct, in the shape DSPy keeps its history."""
    made = ToolCalls.from_dict_list([{"name": c["name"], "args": c["args"], "id": c["id"]} for c in calls])
    made.tool_call_results = ToolCallResults.from_tool_calls_and_values(made, results)
    return {"tool_calls": made, **({THOUGHT: thought} if thought else {})}


def _to_history(messages: list[BaseMessage]) -> dspy.History:
    """The conversation so far. A past reply is a past call to `submit`, which is how ReAct made it."""
    results = {m.tool_call_id: m.text for m in messages if isinstance(m, ToolMessage)}
    events: list[dict[str, Any]] = []
    said: dict[str, str] = {}  # what the customer wrote belongs to the first round that answers it
    for i, m in enumerate(messages):
        if isinstance(m, HumanMessage):
            said = {"customer_message": m.text}
        elif isinstance(m, AIMessage):
            if m.tool_calls:
                events.append(said | _event(m.tool_calls, [results.get(c["id"] or "", "") for c in m.tool_calls],
                                            m.additional_kwargs.get(THOUGHT, "")))
                said = {}
            if m.text:
                reply = {"name": "submit", "args": {"reply": m.text}, "id": f"reply_{i}"}
                events.append(said | _event([reply], ["Sent."]))
                said = {}
    return dspy.History(messages=events)


def _to_messages(events: list[dict[str, Any]]) -> list[BaseMessage]:
    """The tool calls ReAct made in this turn, and their results."""
    messages: list[BaseMessage] = []
    for event in events:
        made = event["tool_calls"]
        calls = [c for c in made.tool_calls if c.name != "submit"]
        if not calls:
            continue
        messages.append(AIMessage(
            "", tool_calls=[{"name": c.name, "args": c.args, "id": c.id} for c in calls],
            additional_kwargs={THOUGHT: str(event.get(THOUGHT) or "")}))
        messages += [ToolMessage(str(r.value), tool_call_id=r.call_id, name=r.name)
                     for r in made.tool_call_results.tool_call_results if r.name != "submit"]
    return messages


def _to_dspy_tool(tool: BaseTool, node: ToolNode, so_far: list[BaseMessage]) -> dspy.Tool:
    """Run the tool through LangGraph's ToolNode, as `create_agent` does.

    The node hands the tool the real conversation, which is what the customer's yes is
    judged from. The model cannot supply its own. `so_far` is shared by all the tools and
    grows with each call, so a tool also sees what was already done in this turn.
    """
    schema = convert_to_openai_tool(tool)["function"]

    def run(**args: Any) -> str:
        call = AIMessage("", tool_calls=[{"name": tool.name, "args": args, "id": f"now-{len(so_far)}"}])
        result = node.invoke({"messages": [*so_far, call]})["messages"][0]
        so_far.extend([call, result])
        return result.text

    return dspy.Tool(run, name=tool.name, desc=schema["description"], args=schema["parameters"]["properties"], arg_types={})


def answer(
    model: BaseChatModel, tools: list[BaseTool], instructions: str, plan: str, messages: list[BaseMessage],
    max_steps: int,
) -> list[BaseMessage]:
    """Answer the customer's last message. Returns the conversation with the new messages added."""
    node, so_far = ToolNode(tools), list(messages)
    react = dspy.ReAct(
        SupportReply.with_instructions(instructions), tools=[_to_dspy_tool(t, node, so_far) for t in tools],
        max_iters=max_steps)
    # Replying is a tool call too, so every round needs one. Without this the model often wrote only its
    # thought, and DSPy then forced a reply before the model had done anything.
    react.react.update_config(tool_choice="required")
    # What code did after the customer's yes comes after their message, but DSPy wants that message last.
    last = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    history = _to_history([*messages[:last], *messages[last + 1:]])
    before = len(history.messages)
    # No cache: a repeated eval must ask the model again, not replay its old answers.
    lm = dspy.LM("langchain/shared", engine=LangChainEngine(model), cache=False)
    # One tool call at a time: the reply is a tool call too, so it could otherwise be
    # written next to an action whose result the model has not seen yet.
    adapter = dspy.ChatAdapter(use_native_function_calling=True, parallel_tool_calls=False)
    with dspy.context(lm=lm, adapter=adapter):
        result = react(customer_message=messages[last].text, plan=plan, history=history)
    return [*messages, *_to_messages(result.history.messages[before:]), AIMessage(result.reply)]
