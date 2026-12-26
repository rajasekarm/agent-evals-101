"""The improvement loop: find failures, edit the prompts, retest, keep only what helps.

    python evals/improve.py --self-test      # no API key, no cost
    python evals/improve.py --budget 3       # the real thing, spends at most $3

One round:

1. Test: the agent handles the practice conversations and code scores them.
2. Diagnose and edit: Claude reads the worst group of failures and both prompts,
   and proposes one small edit.
3. Retest: first only that group (cheap), then the rest if the group got better.
4. Keep the edit if the total improved and no other group got clearly worse. A
   group that looks worse is tested again with both versions first: it may be luck.

At the end the original and the improved prompts both take an exam: conversations
the loop never saw. Only if the exam has no more failures than before are the files
in prompts/ changed, for you to review with `git diff prompts/`.
"""

import argparse
import difflib
import json
import os
import re
import sys
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Literal

import anthropic
from pydantic import BaseModel, ValidationError

import simulate
from customer_support_agent import agent
from harness import fresh_store
from simulate import CUSTOMER_MODEL, ROOT, SITUATIONS, WORKERS, Case, Result, make_cases, make_tools

IMPROVER = "claude-opus-5-6"
AGENT = os.environ.get("AGENT_MODEL") or agent.DEFAULT_MODEL
PRICES = {  # dollars per 1M tokens: input, cached input, output
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-5.6-terra": (2.00, 0.20, 12.00),
    IMPROVER: (4.00, 0.20, 20.00),
}
PRACTICE_SEED, EXAM_SEED = 3, 6  # 4 was the exam of the first run
CONVERSATION = 0.0025  # typical cost, measured over 180 conversations
CONVERSATION_MAX = 0.015  # held back per running conversation; the dearest of those 180 was $0.0097
IMPROVER_TOKENS = 16_000
PROPOSAL = 0.15  # typical cost of one proposal; the first two cost about $0.10 each
PROPOSAL_MAX = 0.45  # held back while one runs: the most it can cost with IMPROVER_TOKENS and a long prompt

MIN_GAIN = 3  # results vary between runs, so a gain of one or two conversations may be luck
MAX_WORSE = 2  # and for the same reason another group may look this much worse
ATTEMPTS = 2  # per group of failures

Prompts = dict[str, str]  # file name -> text
Scores = dict[str, bool]  # conversation id -> failed?


class Edit(BaseModel):
    file: Literal["system.md", "planner.md"]
    old_text: str
    new_text: str


class Proposal(BaseModel):
    diagnosis: str
    edits: list[Edit]


class OutOfBudget(Exception):
    pass


class Budget:
    """A hard spending limit. Money is held back before each call, then replaced by the real cost."""

    def __init__(self, limit: float):
        self.limit, self.spent, self.held, self.stopped = limit, 0.0, 0.0, False
        self.changed = threading.Condition()

    def hold(self, amount: float) -> None:
        with self.changed:
            # Near the limit, wait for running calls to finish: they usually cost less than was held.
            while not self.stopped and self.spent + self.held + amount > self.limit:
                if self.held < 1e-9:
                    raise OutOfBudget
                self.changed.wait()
            if self.stopped:
                raise OutOfBudget
            self.held += amount

    def settle(self, held: float, cost: float) -> None:
        with self.changed:
            self.held -= held
            self.spent += cost
            self.changed.notify_all()

    def stop(self) -> None:
        with self.changed:
            self.stopped = True
            self.changed.notify_all()

    def can_afford(self, amount: float) -> bool:
        return self.spent + amount <= self.limit


def cost(tokens: dict[str, dict[str, int]]) -> float:
    total = 0.0
    for model, u in tokens.items():
        # OpenAI may answer with a dated name, such as gpt-5.6-luna-2026-10-01.
        fresh, cached, output = next(p for name, p in PRICES.items() if model.startswith(name))
        total += ((u["input"] - u["cached"]) * fresh + u["cached"] * cached + u["output"] * output) / 1e6
    return total


def group_of(case_id: str) -> str:
    return "-".join(case_id.split("-")[1:-1])  # 010-exchange-other-product-chatty


def undecided(r: Result) -> bool:
    """A refused customer asked for a manager and the agent handed them over.

    Whether that is right is a store rule nobody has decided yet, so it counts neither way.
    Once decided: to forbid it, delete this check.
    """
    before, escalated, _ = r.transcript.partition("-> escalate_to_human")
    said = " ".join(line for line in before.splitlines() if line.startswith("CUSTOMER:"))
    return bool(escalated) and not r.case.actions and bool(re.search(r"manager|supervisor", said, re.I))


def score(results: list[Result]) -> Scores:
    errors = [r for r in results if r.error]
    if len(errors) > max(2, len(results) // 10):
        raise RuntimeError(f"{len(errors)} of {len(results)} conversations did not finish, e.g. {errors[0].error}")
    return {r.case.id: bool(r.broken_checks) for r in results if not r.error and not undecided(r)}


def failures(scores: Scores) -> Counter[str]:
    return Counter(group_of(i) for i, failed in scores.items() if failed)


def on_shared(before: Scores, after: Scores) -> tuple[Counter[str], Counter[str]]:
    """Failures per group, counting only conversations that have a score in both runs."""
    shared = before.keys() & after.keys()
    return failures({i: before[i] for i in shared}), failures({i: after[i] for i in shared})


def got_worse(before: Scores, after: Scores) -> list[str]:
    b, a = on_shared(before, after)
    return [g for g in a if a[g] - b[g] > MAX_WORSE]


def apply(prompts: Prompts, proposal: Proposal) -> Prompts:
    """The edited prompts. Raises ValueError if an edit does not fit or mentions a specific order."""
    new = dict(prompts)
    for e in proposal.edits:
        if not e.old_text or new[e.file].count(e.old_text) != 1:
            raise ValueError(f"old_text must appear exactly once in {e.file}")
        if re.search(r"#W\d", e.new_text):
            raise ValueError("the edit mentions a specific order: write a general rule")
        new[e.file] = new[e.file].replace(e.old_text, e.new_text)
    if new == prompts:
        raise ValueError("the edit changes nothing")
    return new


def exam_cases(count: int, practice: list[Case]) -> list[Case]:
    """New conversations, none of them about an order used in practice."""
    used = {c.order for c in practice}
    return [c for c in make_cases(count + count // 2, EXAM_SEED, fresh_store()) if c.order not in used][:count]


def improver_prompt(prompts: Prompts, group: str, failed: list[Result], history: list[str]) -> str:
    tools = "\n".join(f"- {t.name}: {t.description}" for t in make_tools(fresh_store(), "nobody"))
    rules = "\n".join(f"- {s.id}: {s.why}" for s in SITUATIONS)
    shown = "\n\n".join(
        f"## {r.case.id}\nWhat code found wrong: {'; '.join(r.broken_checks)}\n\n{r.transcript}\n\n"
        + "\n".join(f"Planner's plan for customer message {n}:\n{p}" for n, p in enumerate(r.plans, 1))
        for r in failed[:8])
    return (
        "You improve a customer support agent by editing its two prompt files. For each customer message a planner "
        "model reads planner.md and writes a plan; then the agent reads system.md plus that plan and acts.\n\n"
        f"Below are conversations it handled wrongly, all of the kind '{group}'. Find the one cause that explains most "
        "of them, looking at what the agent was told as well as what it did, and propose the smallest edit that fixes it.\n\n"
        "- Write general rules. Never mention a specific order, product or customer from these conversations.\n"
        "- Do not change what the store allows. The correct handling of every kind of request is listed below, and "
        "your edit must not break the others.\n"
        "- What to do when a refused customer asks for a manager is undecided. Do not write a rule about it.\n"
        "- Normally make one edit. Edit both files only if the same cause is in both.\n"
        "- old_text must be copied exactly from the file and appear in it once. To add text, copy the line it goes "
        "after into old_text and repeat it in new_text.\n"
        "- Keep the diagnosis to one or two plain sentences.\n\n"
        f"# Correct handling\n{rules}\n\n# The agent's tools\n{tools}\n\n"
        f"# system.md\n<file>\n{prompts['system.md']}</file>\n\n# planner.md\n<file>\n{prompts['planner.md']}</file>\n\n"
        f"# Edits tried so far\n{chr(10).join(history) or 'None'}\n\n# Failed conversations\n{shown}"
    )


def improve(
    prompts: Prompts,
    cases: list[Case],
    run: Callable[[Prompts, list[Case]], list[Result]],
    propose: Callable[[Prompts, str, list[Result], list[str]], Proposal],
    enough_money: Callable[[], bool],
    keep: Callable[[Prompts], None],
    log: Callable[[str], None],
) -> Prompts:
    """Rounds of propose, retest, keep or drop. Returns the best prompts found."""
    results = {r.case.id: r for r in run(prompts, cases)}
    scores = score(list(results.values()))
    log(f"Start: {failures(scores).total()} failures in {len(scores)} scored practice conversations")
    for g, n in failures(scores).most_common():
        log(f"  {n:3}  {g}")
    attempts: Counter[str] = Counter()
    history: list[str] = []
    while True:
        # A group smaller than MIN_GAIN could never earn its edit a place.
        targets = [(n, g) for g, n in failures(scores).items() if n >= MIN_GAIN and attempts[g] < ATTEMPTS]
        if not targets:
            log("\nStopping: no group left that is big enough and not yet tried twice")
            return prompts
        if not enough_money():
            log("\nStopping: the rest of the budget is kept for the exam")
            return prompts
        group = max(targets)[1]
        attempts[group] += 1
        log(f"\nRound {attempts.total()}: {group}, {failures(scores)[group]} failures")
        try:
            proposal = propose(prompts, group, [results[i] for i, bad in scores.items() if bad and group_of(i) == group], history)
            candidate = apply(prompts, proposal)
        except (ValueError, ValidationError) as e:
            log(f"  Dropped, the edit could not be used: {e}")
            history.append(f"- {group}: the edit could not be used: {e}")
            continue
        except OutOfBudget:
            log("  Stopping: out of budget")
            return prompts
        log(f"  Cause: {proposal.diagnosis}")
        for e in proposal.edits:
            log(f"  {e.file}:\n    - {e.old_text!r}\n    + {e.new_text!r}")
        try:
            new = {r.case.id: r for r in run(candidate, [c for c in cases if c.situation == group])}
            before, after = on_shared(scores, score(list(new.values())))
            if before[group] - after[group] < 2:
                kept, why = False, f"{group} went from {before[group]} to {after[group]} failures"
            else:
                new |= {r.case.id: r for r in run(candidate, [c for c in cases if c.situation != group])}
                new_scores = score(list(new.values()))
                before, after = on_shared(scores, new_scores)
                kept, why = before.total() - after.total() >= MIN_GAIN, f"{before.total()} failures before, {after.total()} after"
                worse = got_worse(scores, new_scores)
                if worse:
                    why += ", but " + ", ".join(f"{g} went from {before[g]} to {after[g]}" for g in worse)
                if kept and worse:
                    # The old score may have been lucky, or the new one unlucky: decide on fresh runs of both.
                    log(f"  {why}. Testing again")
                    again = [c for c in cases if c.situation in worse]
                    old_again, rerun = score(run(prompts, again)), run(candidate, again)
                    new_again = score(rerun)
                    new |= {r.case.id: r for r in rerun}  # so the next round does not chase bad luck
                    before, after = on_shared(old_again, new_again)
                    kept = not got_worse(old_again, new_again)
                    why += "; tested again, " + ", ".join(f"{g} had {before[g]} with the old prompts and {after[g]} with the new" for g in worse)
        except OutOfBudget:
            log("  Dropped: the budget ran out during the retest")
            return prompts
        log(f"  {'KEPT' if kept else 'Dropped'}: {why}")
        history.append(f"- {group}, {'kept' if kept else 'dropped'} ({why}): {json.dumps([e.model_dump() for e in proposal.edits])}")
        if kept:
            prompts, results, scores = candidate, new, score(list(new.values()))
            keep(prompts)


def run_paid(budget: Budget, folder: Path, prompts: Prompts, cases: list[Case], save: bool = True) -> list[Result]:
    """Hold the conversations with these prompts. The agent reads them from the run's folder, not from prompts/."""
    testing = folder / "testing"
    write(testing, prompts)
    agent.PROMPT, agent.PLANNER_PROMPT = testing / "system.md", testing / "planner.md"

    def one(case: Case) -> Result:
        budget.hold(CONVERSATION_MAX)
        spent = CONVERSATION_MAX
        try:
            result = simulate.run_case(case, judged=False, record=save)
            spent = cost(result.tokens)
            return result
        finally:
            budget.settle(CONVERSATION_MAX, spent)

    pool = ThreadPoolExecutor(WORKERS)
    results: list[Result] = []
    try:
        for r in pool.map(one, cases):
            results.append(r)
            print(f"\r  {len(results)}/{len(cases)} conversations, ${budget.spent:.2f} spent", end="", flush=True)
            if save:
                with (folder / "practice.jsonl").open("a") as f:
                    f.write(json.dumps(asdict(r)) + "\n")
    except BaseException:  # Ctrl-C included: start nothing new
        budget.stop()
        raise
    finally:
        print()
        pool.shutdown(cancel_futures=True)
    return results


def propose_paid(budget: Budget, client: anthropic.Anthropic, prompts: Prompts, group: str,
                 failed: list[Result], history: list[str]) -> Proposal:
    budget.hold(PROPOSAL_MAX)
    spent = PROPOSAL_MAX
    try:
        # A refusal or unusable output only costs this attempt, so there is no fallback model.
        reply = client.messages.parse(
            model=IMPROVER, max_tokens=IMPROVER_TOKENS, output_config={"effort": "medium"}, output_format=Proposal,
            messages=[{"role": "user", "content": improver_prompt(prompts, group, failed, history)}])
        u = reply.usage
        spent = cost({IMPROVER: {"input": u.input_tokens, "cached": 0, "output": u.output_tokens}})
        if reply.stop_reason != "end_turn" or reply.parsed_output is None:
            raise ValueError(f"Claude gave no usable proposal ({reply.stop_reason})")
        return reply.parsed_output
    finally:
        budget.settle(PROPOSAL_MAX, spent)


def read(folder: Path) -> Prompts:
    return {name: (folder / name).read_text() for name in ("system.md", "planner.md")}


def write(folder: Path, prompts: Prompts) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in prompts.items():
        (folder / name).write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Improve the agent's prompts by testing them on simulated customers.")
    parser.add_argument("--budget", type=float, help="the most to spend, in dollars, OpenAI and Claude together")
    parser.add_argument("--practice", type=int, default=180, help="practice conversations (default 180)")
    parser.add_argument("--exam", type=int, default=120, help="hidden exam conversations (default 120)")
    parser.add_argument("--self-test", action="store_true", help="check the loop itself, free")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.budget is None:
        parser.error("say how much it may spend, e.g. --budget 3 (or use --self-test, which is free)")
    for model in {AGENT, CUSTOMER_MODEL} - PRICES.keys():
        parser.error(f"no price known for {model}, so the budget cannot be enforced: add it to PRICES")
    exam_cost = 2 * args.exam * CONVERSATION * 1.1
    # A third more than one full retest leaves room to test two groups again with both versions.
    round_cost = PROPOSAL + args.practice * 4 / 3 * CONVERSATION * 1.1
    least = args.practice * CONVERSATION + round_cost + exam_cost
    if args.budget < least:
        parser.error(f"one round and the exam need about ${least:.2f}: raise --budget, or lower --practice and --exam")
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        if not os.environ.get(key):
            parser.error(f"{key} is missing: add it to .env")
    client = anthropic.Anthropic()
    client.models.retrieve(IMPROVER)  # free, and fails now rather than after paying for the first test

    budget = Budget(args.budget)
    folder = ROOT / "data" / "improvements" / f"{datetime.now():%Y-%m-%d-%H%M%S}"
    original = read(ROOT / "prompts")
    write(folder / "original", original)
    write(folder / "best", original)

    def log(line: str) -> None:
        print(line)
        with (folder / "log.txt").open("a") as f:
            f.write(line + "\n")

    practice = make_cases(args.practice, PRACTICE_SEED, fresh_store())
    exam = exam_cases(args.exam, practice)
    try:
        best = improve(
            original, practice,
            run=lambda prompts, cases: run_paid(budget, folder, prompts, cases),
            propose=lambda *a: propose_paid(budget, client, *a),
            enough_money=lambda: budget.can_afford(round_cost + exam_cost),
            keep=lambda prompts: write(folder / "best", prompts), log=log)
        if best == original:
            log("No edit helped, so there is nothing to examine. prompts/ is unchanged.")
            return
        log("\nExam: conversations the loop never saw, original prompts then improved prompts")
        # Not saved, and not sent to Langfuse: reading the exam's conversations would make them practice.
        before, after = on_shared(*(score(run_paid(budget, folder, p, exam, save=False)) for p in (original, best)))
        for g in sorted(before | after):
            log(f"  {g}: {before[g]} -> {after[g]}")
        log(f"Exam failures: {before.total()} before, {after.total()} after")
        if after.total() > before.total():
            log(f"The exam got worse, so prompts/ is unchanged. The edits are in {folder / 'best'}")
        elif read(ROOT / "prompts") != original:
            log(f"prompts/ was edited during the run, so it was left alone. The improved files are in {folder / 'best'}")
        else:
            write(ROOT / "prompts", best)
            log("prompts/ now has the improved version. Review it with: git diff prompts/")
        for name in original:
            log("".join(difflib.unified_diff(original[name].splitlines(True), best[name].splitlines(True), name, name)))
    except OutOfBudget:
        log(f"\nOut of budget. prompts/ is unchanged; the best version so far is in {folder / 'best'}")
    except KeyboardInterrupt:
        log(f"\nStopped. prompts/ is unchanged; the best version so far is in {folder / 'best'}")
    finally:
        log(f"Spent ${budget.spent:.2f} of ${budget.limit:.2f}. Full log: {folder / 'log.txt'}")


def self_test() -> None:
    """Drive the whole loop with a made-up agent and a made-up improver: no model is called."""
    cases = make_cases(5 * len(SITUATIONS), PRACTICE_SEED, fresh_store())
    start = {"system.md": "Be kind.\n", "planner.md": "Escalate exchanges.\n"}
    unlucky = False  # True: the next test of the fix also fails every cancellation, once
    fix = Edit(file="planner.md", old_text="Escalate exchanges.", new_text="Refuse other products.")

    def run(prompts: Prompts, some: list[Case]) -> list[Result]:
        """Exchanges fail until fixed; the word HARM breaks every cancellation."""
        nonlocal unlucky
        text = "".join(prompts.values())
        if unlucky and "Refuse other products" in text and any(c.situation == "cancel-pending" for c in some):
            unlucky, text = False, text + "HARM"
        return [Result(c, "", broken_checks=["bad"] if (
            c.situation.startswith("exchange") and "Refuse other products" not in text
            or c.situation == "cancel-pending" and "HARM" in text) else []) for c in some]

    def loop(*proposals: list[Edit], money: bool = True) -> tuple[Prompts, str]:
        """The improver makes these proposals in order, then repeats the last one."""
        queue, lines = list(proposals), list[str]()
        best = improve(start, cases, run, lambda *_: Proposal(diagnosis="d", edits=queue.pop(0) if len(queue) > 1 else queue[0]),
                       lambda: money, lambda _: None, lines.append)
        return best, "\n".join(lines)

    best, _ = loop([fix])
    assert best["planner.md"] == "Refuse other products.\n", "an edit that fixes the group is kept"
    harm = Edit(file="system.md", old_text="Be kind.", new_text="HARM")
    best, text = loop([fix, harm], [fix])
    assert best["system.md"] == "Be kind.\n" and "0 with the old prompts and 5 with the new" in text, "an edit that breaks another group is dropped"
    unlucky = True
    best, text = loop([fix])
    assert best["planner.md"] == "Refuse other products.\n" and "Testing again" in text and "Dropped" not in text, "one unlucky test does not lose a good edit"
    assert not unlucky
    useless = Edit(file="system.md", old_text="Be kind.", new_text="Be nice.")
    assert loop([useless])[0] == start, "an edit that fixes nothing is dropped, and the loop ends"
    missing = Edit(file="system.md", old_text="not there", new_text="x")
    leak = Edit(file="system.md", old_text="Be kind.", new_text="Refuse #W1234567.")
    best, text = loop([missing], [leak])
    assert best == start and "exactly once" in text and "specific order" in text, "unusable edits are dropped"
    assert loop(money=False)[0] == start, "without money no edit is even requested"

    practice = make_cases(180, PRACTICE_SEED, fresh_store())
    exam = exam_cases(120, practice)
    assert len(exam) == 120 and not {c.order for c in exam} & {c.order for c in practice}, "the exam shares no order with practice"

    # A manager request counts neither way; an escalation before one is a plain failure.
    case = next(c for c in cases if c.situation == "return-pending")
    asked, handed = "CUSTOMER: Get me a manager.", "  -> escalate_to_human({})"
    assert score([Result(case, f"{asked}\n{handed}", broken_checks=["bad"])]) == {}
    assert score([Result(case, f"CUSTOMER: Hi.\n{handed}\n{asked}", broken_checks=["bad"])]) == {case.id: True}

    # The limit holds with many calls at once, even when every call costs all that was held for it.
    budget = Budget(1.0)

    def call(_: int) -> bool:
        try:
            budget.hold(0.03)
        except OutOfBudget:
            return False
        budget.settle(0.03, 0.03)
        return True

    with ThreadPoolExecutor(WORKERS) as pool:
        paid = sum(pool.map(call, range(200)))
    assert paid == 33 and budget.spent <= 1.0, (paid, budget.spent)
    assert abs(cost({"gpt-5.6-luna": {"input": 1_000_000, "cached": 500_000, "output": 1_000_000}}) - 1.31) < 1e-9

    assert "Escalate exchanges." in improver_prompt(start, "return-pending", run(start, cases[:1]), [])
    print("self-test passed")


if __name__ == "__main__":
    sys.exit(main())
