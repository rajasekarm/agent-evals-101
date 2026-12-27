"""Does the agent send Claude requests it accepts? Free: the HTTP call is replaced, so no key and no cost.

    pytest evals/test_claude.py
"""

import copy
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage

from customer_support_agent import agent, version
from customer_support_agent.agent import build_workflow, default_model, make_tools, run_agent
from harness import fresh_store
from test_confirm import CANCEL, PENDING, PENDING_OWNER, status

MODELS = ["claude-haiku-5-5", "claude-sonnet-5-6"]
THINKING = {"type": "thinking", "thinking": "", "signature": "signed"}


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every request, answered from `moves` as the real API would: thinking first, then text or a tool call."""
    from anthropic.types import Message
    from langchain_anthropic import ChatAnthropic

    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    monkeypatch.setenv("VERIFIER", "off")  # the scripted agent makes up the reason; test_verifier.py checks that
    monkeypatch.delenv("AGENT_FRAMEWORK", raising=False)
    requests: list[dict[str, Any]] = []
    moves: list[Any] = [("get_order", {"order_id": PENDING}), CANCEL, "Shall I?", "It is cancelled."]

    def create(self: Any, request: dict[str, Any]) -> Any:
        requests.append(copy.deepcopy(request))
        planning = request.get("tool_choice") == {"type": "none"}
        move: Any = "1. Follow the script." if planning else moves.pop(0)
        block = {"type": "text", "text": move} if isinstance(move, str) else {
            "type": "tool_use", "id": f"toolu_{len(requests)}", "name": move[0], "input": move[1]}
        reply = Message.model_validate({
            "id": "msg", "type": "message", "role": "assistant", "model": request["model"], "content": [THINKING, block],
            "stop_reason": "end_turn" if isinstance(move, str) else "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}})
        return SimpleNamespace(parse=lambda: reply, headers={})

    monkeypatch.setattr(ChatAnthropic, "_create", create)
    return requests


def blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    return message["content"] if isinstance(message["content"], list) else [{"type": "text", "text": message["content"]}]


@pytest.mark.parametrize("name", MODELS)
def test_a_cancellation_over_two_messages(name: str, sent: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MODEL", name)
    conn = fresh_store()
    first = run_agent("Cancel " + PENDING, PENDING_OWNER, conn=conn)
    history: list[BaseMessage] = first["messages"]
    assert first["plan"] == "1. Follow the script."  # the text, not the thinking around it
    assert status(conn, PENDING) == "pending" and "Please confirm:" in history[-1].text
    assert all(isinstance(m.content, str) for m in history if isinstance(m, AIMessage))
    second = run_agent("yes", PENDING_OWNER, conn=conn, history=history)
    assert status(conn, PENDING) == "cancelled" and second["messages"][-1].text == "It is cancelled."

    assert len(sent) == 6  # a plan and three calls, then a plan and one
    for r in sent:
        assert r["model"] == name and r["output_config"] == {"effort": "medium"} and r["thinking"]["type"] == "adaptive"
        assert not {"temperature", "top_p", "top_k"} & r.keys()
        assert r["tools"] and r.get("tool_choice", {"type": "auto"})["type"] in ("auto", "none")  # Sonnet refuses a forced call
        assert r["cache_control"] == agent.CACHE and r["system"][0]["cache_control"] == agent.CACHE
        assert r["messages"][-1]["role"] == "user"
        assert all(b["type"] != "text" or b["text"].strip() for m in r["messages"] for b in blocks(m))  # empty text is refused
    agent_calls = [r for r in sent if "tool_choice" not in r]
    assert len({r["system"][0]["text"] for r in agent_calls}) == 1, "the marked part must not change, or nothing is reused"

    def thoughts(r: dict[str, Any]) -> int:
        return sum(b["type"] == "thinking" for m in r["messages"] for b in blocks(m))
    # Sent back within the turn that made it, and gone in the next one, where the plan is another.
    assert [thoughts(r) for r in sent] == [0, 0, 1, 2, 0, 0]


def test_claude_with_dspy_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MODEL", MODELS[0])
    monkeypatch.setenv("AGENT_FRAMEWORK", "dspy")
    with pytest.raises(ValueError, match="AGENT_FRAMEWORK=langchain"):
        default_model()


def test_luna_is_still_the_default_and_gets_what_it_got(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-key")
    model = default_model()
    assert getattr(model, "model_name") == "gpt-5.6-luna" and getattr(model, "reasoning_effort") == "none"
    assert agent._system(model, "rules", "\n\nplan").content == "rules\n\nplan"  # one plain text, as before


def test_the_version_names_the_claude_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    monkeypatch.setenv("AGENT_MODEL", MODELS[0])
    monkeypatch.delenv("AGENT_FRAMEWORK", raising=False)
    model = default_model()
    build_workflow(model, tools := make_tools(fresh_store(), PENDING_OWNER))
    name, params = version.describe("langchain", model, tools, {}, 20)
    assert name.startswith("langchain-claude-haiku-5-5-") and params["reasoning_effort"] == "medium"
    assert "sk-secret" not in str(params)
