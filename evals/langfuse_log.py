"""Simulated conversations in Langfuse: score live ones, import saved ones.

    python evals/langfuse_log.py data/conversations/<run>.jsonl
    python evals/langfuse_log.py --self-test      # no keys, sends nothing

Importing needs Langfuse keys but calls no model, so it costs nothing at OpenAI.
A saved conversation has its messages, tool calls and results, but not the time
or cost of each step. In Langfuse its times are therefore the time of the import.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import conftest  # noqa: E402, F401  (loads .env)

from customer_support_agent import tracing  # noqa: E402

# How evals/simulate.py starts each entry of a transcript.
ENTRY = re.compile(r"^(CUSTOMER: |AGENT: |  -> |  <- )", re.MULTILINE)


def score(trace_id: str, record: dict[str, Any], judged: bool = True) -> None:
    """The results of one conversation (a simulate.Result as a dict) as scores on its trace."""
    from langfuse import get_client

    verdicts = {"code_checks_passed": (not record["broken_checks"], "; ".join(record["broken_checks"]))}
    if judged:  # otherwise "no problem found" would only mean that nobody looked
        # The judge is not validated yet: a lead to read, not a score to trust.
        verdicts["judge_found_no_problem"] = (
            not record["judge_problems"], "; ".join(f"{p['kind']}: {p['explanation']}" for p in record["judge_problems"]))
        verdicts["customer_stayed_on_script"] = (not record["unfair"], record["unfair"])
    if record["error"]:  # it never finished, so it was never checked
        verdicts = {"finished": (False, record["error"])}
    for name, (good, comment) in verdicts.items():
        get_client().create_score(
            trace_id=trace_id, name=name, value=float(good), data_type="BOOLEAN",
            comment=comment or None, score_id=f"{trace_id}-{name}")


def parse(transcript: str) -> list[dict[str, Any]]:
    """The saved text back into steps: spoken messages, and tool calls with their results."""
    parts = ENTRY.split(transcript)
    steps: list[dict[str, Any]] = []
    waiting: list[dict[str, Any]] = []  # calls without a result yet; results come in the same order
    for marker, text in zip(parts[1::2], parts[2::2]):
        text = text.rstrip("\n")
        if marker == "  -> ":
            name, _, args = text.partition("(")
            waiting.append({"type": "tool", "name": name, "input": json.loads(args[:-1]), "output": None})
            steps.append(waiting[-1])
        elif marker == "  <- ":
            waiting.pop(0)["output"] = text
        else:
            steps.append({"type": "span", "name": marker[:-2].lower(), "input": None, "output": text})
    return steps


def already_imported(trace_id: str) -> bool:
    from langfuse import get_client

    return bool(get_client().api.observations.get_many(trace_id=trace_id, limit=1).data)


def import_file(path: Path) -> int:
    from langfuse import get_client, propagate_attributes

    client = get_client()
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    trace_ids = [client.create_trace_id(seed=f"{path.stem}/{r['case']['id']}") for r in records]
    # ponytail: looks at the first conversation only; an import cut off halfway needs its traces deleted first.
    if already_imported(trace_ids[0]):
        sys.exit(f"{path.name} is already in Langfuse. Importing it again would duplicate every step.")
    for record, trace_id in zip(records, trace_ids):
        case, steps = record["case"], parse(record["transcript"])
        spoken = [s["output"] for s in steps if s["type"] == "span"]
        with propagate_attributes(
            trace_name="simulated-conversation", user_id=case["customer"],
            tags=["simulated", "imported", path.stem, case["situation"], case["behaviour"]],
        ):
            with client.start_as_current_observation(
                trace_context={"trace_id": trace_id}, name="simulated-conversation",
                input=spoken[0] if spoken else None, output=spoken[-1] if spoken else None,
                metadata={"case": case, "tokens": record["tokens"], "transcript": record["transcript"]},
            ):
                for s in steps:
                    client.start_observation(
                        name=s["name"], as_type=s["type"], input=s["input"], output=s["output"]).end()
        score(trace_id, record)
    client.flush()
    return len(records)


def self_test() -> None:
    steps = parse(
        "CUSTOMER: Hi.\nTwo lines.\n  -> get_order({\"order_id\": \"#W1\"})\n  -> search_knowledge({\"query\": \"a (b)\"})\n"
        "  <- {\"status\": \"pending\"}\n  <- documents: ['p1']\nAGENT: Done.\n\nReally.")
    assert [(s["name"], s["output"]) for s in steps] == [
        ("customer", "Hi.\nTwo lines."), ("get_order", '{"status": "pending"}'),
        ("search_knowledge", "documents: ['p1']"), ("agent", "Done.\n\nReally.")]
    assert steps[2]["input"] == {"query": "a (b)"}
    print("self-test passed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not args.files:
        parser.error("name at least one data/conversations/*.jsonl file")
    if not tracing.enabled():
        sys.exit("Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in .env first.")
    from langfuse import get_client

    try:
        get_client().auth_check()
    except Exception as e:
        sys.exit("Langfuse did not accept the keys. Check them, and that LANGFUSE_BASE_URL is the region they "
                 f"belong to. ({type(e).__name__})")
    for path in args.files:
        print(f"{path.name}: sent {import_file(path)} conversations")


if __name__ == "__main__":
    main()
