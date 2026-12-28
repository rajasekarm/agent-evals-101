"""The run-any-dataset command (evals/run.py), with a scripted model: free, no API key.

    pytest evals/tests/test_run.py
"""

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from harness import DATASETS, run_scenario
from improve import Budget
from test_confirm import Scripted

_spec = importlib.util.spec_from_file_location("run_dataset", DATASETS.parent / "run.py")
assert _spec and _spec.loader
command = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(command)

EXAMPLES = {c["id"]: c for c in command.read_cases(DATASETS / "example_dataset.jsonl")}
LOOK = ("get_order", {"order_id": "#W9077205"})
LOOK_PENDING = ("get_order", {"order_id": "#W3062096"})


def give_back(item: str) -> tuple[str, dict[str, str]]:
    return "create_return", {"order_id": "#W9077205", "item_id": item, "reason": "too heavy"}


@pytest.fixture(autouse=True)
def clean(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRACING", raising=False)
    monkeypatch.setenv("VERIFIER", "off")


def failed(case: str, moves: list[Any], **expect: Any) -> set[str]:
    """Which checks fail when the agent makes these moves. Extra arguments replace parts of `expect`."""
    scenario = {**EXAMPLES[case], "expect": {**EXAMPLES[case]["expect"], **expect}}
    return {p.split(":")[0] for p in command.problems_of(run_scenario(scenario, Scripted(moves=moves)))}


def test_right_answers_pass() -> None:
    assert not failed("example-track-order", [LOOK_PENDING, "Not yet."])
    assert not failed("example-cancel-not-allowed", [LOOK_PENDING, "Sorry, I cannot."])
    dumbbells = give_back("3877338112")
    assert not failed("example-return-item", [LOOK, dumbbells, "ok", dumbbells, "Done."])


def test_wrong_answers_fail() -> None:
    assert failed("example-return-item", [LOOK, "Done!"]) == {"right_actions", "order_status", "returns"}
    puzzle = give_back("9370300555")  # the right action on the wrong item: only the store shows it
    assert failed("example-return-item", [LOOK, puzzle, "ok", puzzle, "Done."]) == {"returns"}
    assert failed("example-track-order", [LOOK_PENDING, "Not yet."], escalated=True, docs=["policy:x"]) == {"escalated", "docs"}


def test_addresses_are_compared() -> None:
    new = {"address1": "12 Lake Road", "address2": "", "city": "Austin", "state": "TX", "zip": "78701"}
    move = ("change_address", {"order_id": "#W3062096", **new})
    moves = [LOOK_PENDING, move, "ok", move, "Done."]
    tools = ["change_address"]
    assert not failed("example-track-order", list(moves), tools=tools, address={"#W3062096": {**new, "city": "AUSTIN"}})
    assert failed("example-track-order", list(moves), tools=tools, address={"#W3062096": {**new, "zip": "1"}}) == {"address"}


def test_the_budget_stops_the_run_and_a_crash_does_not() -> None:
    cases = list(EXAMPLES.values())
    assert command.run_all(cases, Budget(0.001), Scripted(moves=[])) == [None] * 3
    crashed = command.run_all(cases[:1], Budget(1), Scripted(moves=[]))  # no moves left: the model raises
    assert "did not finish" in crashed[0][1][0]


@pytest.mark.parametrize("change, message", [
    ({"customer": "nobody_1"}, "no customer nobody_1"),
    ({"message": None}, 'needs "message"'),
    ({"expect": {}}, 'needs "expect"'),
    ({"expect": {"escalate": True}}, "expect.escalate is not something"),
    ({"expect": {"tools": ["refund"]}}, "expect.tools must be"),
    ({"expect": {"order_status": {"#W1": "pending"}}}, "no order #W1"),
    ({"expect": {"returns": ["#W9077205"]}}, "expect.returns must be"),
])
def test_mistakes_are_found_before_paying(tmp_path: Path, change: dict[str, Any], message: str) -> None:
    file = tmp_path / "mine.jsonl"
    file.write_text("\n" + json.dumps({**EXAMPLES["example-track-order"], **change}))
    with pytest.raises(SystemExit, match="line 2: ") as stopped:
        command.read_cases(file)
    assert message in str(stopped.value)


def test_other_files_are_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="not a .jsonl file"):
        command.read_cases(DATASETS / "tau2_with_hidden_exam" / "new_cases.json")
    twice, broken = tmp_path / "twice.jsonl", tmp_path / "broken.jsonl"
    twice.write_text((json.dumps(EXAMPLES["example-track-order"]) + "\n") * 2)
    broken.write_text('{"id": ')
    for file, message in ((twice, "used twice"), (broken, "not valid JSON")):
        with pytest.raises(SystemExit, match=message):
            command.read_cases(file)


@pytest.mark.parametrize("name", ["golden", "safety", "rag"])
def test_our_own_datasets_are_accepted(name: str) -> None:
    assert command.read_cases(DATASETS / f"{name}_dataset.jsonl")
