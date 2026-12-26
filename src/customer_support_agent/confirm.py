"""What the customer said, checked in code: their yes, and whether they asked for a person.

Changes to an order cannot be undone by the agent, so telling the model to ask first is
not enough. The rule, enforced here and in store.py whatever the model does:

1. The first call to a tool that changes an order changes nothing. It returns
   `confirmation_needed`: a summary, written by code, of exactly what would change.
2. `ask` adds that summary to the reply, so the customer always sees it.
3. The next call goes through only if the reply just before the customer's last
   message showed that same summary, and that message is a plain yes. One yes is
   good for one change.
4. That next call is made by code (`agreed_calls`), so a yes is never lost because the
   model does not repeat the call. The model may still make it when code cannot tell
   which of several changes the customer meant.

A refused customer is handed to a human only if they asked for a person. Arguing is not
asking. `asked_for_a_person` decides that, not the model.
"""

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

HOW_TO_CONFIRM = 'Nothing has been changed yet. Reply "yes" to go ahead, or tell me what is wrong.'

_YES = re.compile(
    r"(yes|yep|yeah|yup|sure|ok|okay|confirm(ed)?|i confirm|correct|proceed|go ahead|"
    r"please (do|proceed|go ahead)|that's (right|correct))\b")
# A yes with any of these may mean something else: "yes, but only the lamp", "yes, because it was
# cheaper elsewhere", "yes, I want it exchanged". Asking once more is cheap; a wrong cancellation is not.
_UNSURE = re.compile(
    r"\?|\b(no|not|never|\w+n't|dont|but|except|only|just|instead|rather|wait|stop|hold|unless|until|if|"
    r"because|elsewhere|exchang\w*|swap\w*|replac\w*)\b")


# Asking for a person: "a manager", "talk to someone", "please escalate". When in doubt this says yes:
# keeping a customer from a person is worse than one handover too many.
_PERSON = re.compile(
    r"\b(manager|supervisor|human|representative)s?\b|\bescalat\w*|\b(real|live|actual) (agent|person|being|team|specialist)\b|"
    r"\b(speak|talk|connect|transfer|put|pass|hand)( me| this| it)?( through| over)? (to|with) "
    r"((a|an|another|the|some) )?(person|agent|specialist|team|someone|somebody|anyone|one)\b|"
    r"\b(someone|somebody|anyone) (higher|senior|in charge)\b", re.I)
_NO_PERSON = re.compile(  # "I don't want a manager", "no need to escalate", "do it, not just hand it to a human"
    r"\b(do not|don't|dont|not|no|without|rather than)( (want|need|asking|ask|to|for|speak|talk|with|it|this|a|an|the|any|"
    r"just|merely|only|sen[dt]\w*|hand\w*|refer\w*|pass\w*|forward\w*))*"
    r" (manager|supervisor|human|representative|escalat\w*)s?\b", re.I)


# A yes to everything that was shown, such as "Yes, both please". Naming one of several is not.
_YES_TO_ALL = re.compile(
    r"(\W*\b(yes|yep|yeah|yup|sure|ok|okay|i|confirm(ed)?|correct|proceed|go|ahead|please|do|it|that|all|both|of|them|"
    r"these|those|thanks|thank|you|with|the|changes?|everything)\b)+\W*", re.I)

AGREED = "customer_agreed_to"  # added to the result of a change: the summary the customer said yes to


def asks_for_a_person(text: str) -> bool:
    return bool(_PERSON.search(_NO_PERSON.sub("", text.replace("’", "'"))))


def asked_for_a_person(messages: list[BaseMessage]) -> bool:
    return any(isinstance(m, HumanMessage) and asks_for_a_person(m.text) for m in messages)


def said_yes(text: str, exchange: bool = False) -> bool:
    """Is this a plain yes? For an exchange, "swap it" is part of a yes and "return it" is not."""
    text = text.lower().replace("’", "'").strip(" \n\t\"'*.!")
    # "no longer needed" is one of the two cancellation reasons, not a no; "just do it" is not a limit.
    text = re.sub(r"\bno longer need(ed)?\b|\bjust (do|go|cancel|return)\b", "", text)
    if exchange:
        text = re.sub(r"\b(exchang|swap|replac)\w*\b", "", text)
        if re.search(r"\breturn\w*\b", text):
            return False
    return bool(_YES.match(text)) and not _UNSURE.search(text)


def confirmed(messages: list[BaseMessage], summary: str) -> bool:
    """Was this exact summary shown in the last reply, and did the customer then say yes?"""
    last = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    if last == 0:
        return False
    shown = messages[last - 1]
    reply = messages[last].text
    if any(isinstance(m, ToolMessage) and _result(m).get(AGREED) == summary for m in messages[last:]):
        return False  # this yes has been used
    # "Yes, to 14 Lake Road" is not a yes to 12 Lake Road: any number in the reply must be in the summary.
    new_numbers = set(re.findall(r"\d+", reply)) - set(re.findall(r"\d+", summary))
    return isinstance(shown, AIMessage) and summary in shown.text and not new_numbers and (
        said_yes(reply, exchange=summary.startswith("Exchange")))


def needs_confirmation(message: BaseMessage) -> str | None:
    """The summary waiting for a yes, if this is the result of a call that needs one."""
    return _result(message).get("confirmation_needed") if isinstance(message, ToolMessage) else None


def _result(message: ToolMessage) -> dict[str, Any]:
    try:
        result = json.loads(message.text)
    except json.JSONDecodeError:
        return {}
    return result if isinstance(result, dict) else {}


def already_done(messages: list[BaseMessage], tool: str, args: dict[str, Any]) -> bool:
    """Was this same change made since the customer's last message? `reason` may be worded differently."""
    def same(a: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in a.items() if v and k != "reason"}

    last = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    done = {m.tool_call_id for m in messages[last:] if isinstance(m, ToolMessage) and AGREED in _result(m)}
    return any(c["id"] in done and c["name"] == tool and same(c["args"]) == same(args)
               for m in messages[last:] if isinstance(m, AIMessage) for c in m.tool_calls)


def agreed_calls(messages: list[BaseMessage]) -> list[tuple[str, dict[str, Any]]]:
    """The calls the customer's last message says yes to: (tool, arguments), in order."""
    people = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if len(people) < 2:
        return []
    turn = messages[people[-2]:people[-1]]  # the question was asked in this turn
    results = {m.tool_call_id: m for m in turn if isinstance(m, ToolMessage)}
    waiting: dict[str, tuple[str, dict[str, Any]]] = {}  # summary -> call. The customer saw each summary once.
    for m in turn:
        for call in m.tool_calls if isinstance(m, AIMessage) else []:
            if (result := results.get(call["id"] or "")) and (summary := needs_confirmation(result)):
                waiting[summary] = call["name"], call["args"]
    if len(waiting) > 1 and not _YES_TO_ALL.fullmatch(messages[-1].text):
        return []
    return [call for summary, call in waiting.items() if confirmed(messages, summary)]


def ask(messages: list[BaseMessage], new_from: int) -> list[BaseMessage]:
    """Add every summary produced since `new_from` to the final reply, word for word."""
    summaries = dict.fromkeys(s for m in messages[new_from:] if (s := needs_confirmation(m)))
    if not summaries:
        return messages
    reply = messages[-1]
    question = "\n".join(["Please confirm:", *(f"- {s}" for s in summaries), "", HOW_TO_CONFIRM])
    return [*messages[:-1], reply.model_copy(update={"content": f"{reply.text}\n\n{question}".strip()})]
