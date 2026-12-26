"""The customer's yes, checked in code.

Changes to an order cannot be undone by the agent, so telling the model to ask first is
not enough. The rule, enforced here and in store.py whatever the model does:

1. The first call to a tool that changes an order changes nothing. It returns
   `confirmation_needed`: a summary, written by code, of exactly what would change.
2. `ask` adds that summary to the reply, so the customer always sees it.
3. The next call goes through only if the reply just before the customer's last
   message showed that same summary, and that message is a plain yes.
"""

import json
import re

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
    # "Yes, to 14 Lake Road" is not a yes to 12 Lake Road: any number in the reply must be in the summary.
    new_numbers = set(re.findall(r"\d+", reply)) - set(re.findall(r"\d+", summary))
    return isinstance(shown, AIMessage) and summary in shown.text and not new_numbers and (
        said_yes(reply, exchange=summary.startswith("Exchange")))


def needs_confirmation(message: BaseMessage) -> str | None:
    """The summary waiting for a yes, if this is the result of a call that needs one."""
    if not isinstance(message, ToolMessage):
        return None
    try:
        result = json.loads(message.text)
    except json.JSONDecodeError:
        return None
    return result.get("confirmation_needed") if isinstance(result, dict) else None


def ask(messages: list[BaseMessage], new_from: int) -> list[BaseMessage]:
    """Add every summary produced since `new_from` to the final reply, word for word."""
    summaries = dict.fromkeys(s for m in messages[new_from:] if (s := needs_confirmation(m)))
    if not summaries:
        return messages
    reply = messages[-1]
    question = "\n".join(["Please confirm:", *(f"- {s}" for s in summaries), "", HOW_TO_CONFIRM])
    return [*messages[:-1], reply.model_copy(update={"content": f"{reply.text}\n\n{question}".strip()})]
