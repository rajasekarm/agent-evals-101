# Remove DSPy

## Goal

The support agent has one version, LangChain's, with no DSPy left to install, run, test or explain.

## Context

Input (Raja, chat, 2026-12-27): "remove DSPy completely."

Already works: LangChain is the default loop (`src/customer_support_agent/agent.py:352`), and DSPy is loaded only when `AGENT_FRAMEWORK=dspy` is set (`src/customer_support_agent/agent.py:405`). The two scored about the same (`IMPROVEMENT.md:291`).

Out of scope: changes to the LangChain agent's behavior, prompts, tools or rules; paid runs; the separate checkout in `.claude/worktrees/verifier`.

## Requirements

- R1: As the project owner, I want the agent to have only the LangChain version, so that there is one agent to understand and improve
  - ask the agent a question → it answers the same way as before
  - say yes to a proposed change → the change is made, as before
  - start a simulation or practice run → it runs the LangChain agent
  - run with the old "use DSPy" setting still on → the setting is ignored and the LangChain agent answers
- R2: As a developer setting up the project, I want DSPy gone from the install list and the settings, so that I install and configure only what is used
  - install the project from scratch → DSPy is not installed, and the agent and free tests work
  - open the example settings file → there is no choice of agent loop
- R3: As a developer, I want the free tests to cover only the version that exists, so that a passing result means the real agent works
  - run the free tests → all pass, and every LangChain check that ran before still runs
- R4: As a reader of the project, I want the guide to describe only the current agent, so that I do not try a version that is gone
  - read the README → no DSPy section, command or file is mentioned
- R5: As the project owner, I want past results to stay understandable, so that I can still see why LangChain was kept
  - read the improvement log → the DSPy comparison is still there, with a line saying DSPy was removed and when
  - compare new runs with old LangChain runs → both have "langchain" in their names, so they line up
  - look for the saved DSPy conversations → they are still there, and so are their MLflow records

## Graph

(M1/T1 ∥ M1/T3) → M1/T2

**Verification:** each task is built by one agent, then checked by another using its Verify. A failure goes back for a fix a limited number of times, then the task is Blocked. Rules: `plan-runner`.

## M1: One agent, and no DSPy to install

**Demo:** `git grep -il -e dspy -e AGENT_FRAMEWORK -- ':!docs/plans'` shows only `IMPROVEMENT.md`, and `AGENT_FRAMEWORK=dspy .venv/bin/python -m pytest -q evals/test_confirm.py evals/test_claude.py evals/test_tracing.py evals/test_verifier.py` has no failures.

| Task | Do | Req | Files | Depends | Verify | Status |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | Delete the DSPy loop and the choice of framework, with the tests that covered them | R1, R3, R5 | `src/customer_support_agent/dspy_agent.py` (delete), `src/customer_support_agent/agent.py`, `src/customer_support_agent/tracing.py`, `evals/simulate.py`, `evals/tau.py`, `evals/test_confirm.py`, `evals/test_claude.py`, `evals/test_tracing.py`, `evals/test_verifier.py` | None | `AGENT_FRAMEWORK=dspy .venv/bin/python -m pytest -q evals/test_confirm.py evals/test_claude.py evals/test_tracing.py evals/test_verifier.py` → 128 tests, 0 failed, only MLflow tests may skip; `git grep -niE "dspy\|AGENT_FRAMEWORK" -- src evals` → no output; `.venv/bin/python evals/simulate.py --help` and `.venv/bin/python evals/tau.py --help` → exit 0; `git diff` shows both still end run names in `-langchain` | Done |
| T2 | Remove DSPy from the install list and the example settings | R2 | `requirements.txt`, `.env.example` | T1 | In a new temporary environment, `pip install -r requirements.txt`, then `python -c "import dspy"` → `ModuleNotFoundError`, and the four test files from T1 → 0 failed; `grep -niE "dspy\|AGENT_FRAMEWORK" requirements.txt .env.example` → no output | Done |
| T3 | Describe only the current agent in the README, and note the removal in the improvement log | R4, R5 | `README.md`, `IMPROVEMENT.md` | None | `grep -niE "dspy\|AGENT_FRAMEWORK" README.md` → no output; `git diff IMPROVEMENT.md` → only added lines, saying DSPy was removed on the day of the change, at steps 15 and 20 | Done |

### M1/T1 notes

- **Contract:** saved runs still end in `-langchain`, simulation tags still include `langchain`, and version names still start with `langchain-` (`evals/simulate.py:310`, `evals/simulate.py:414`, `evals/tau.py:274`, `src/customer_support_agent/agent.py:389`).
- **Approach:** delete `framework()` and `MAX_STEPS`, and write `"langchain"` where the name is needed. Leave `version.describe` as it is, because its settings are what MLflow compares.
- **Constraints:** no change to LangChain behavior, prompts or tools. Work on a branch, not `main`. Do not touch `data/conversations`, MLflow records or `.claude/worktrees/verifier`.
- **Edge cases:** the four test files have 222 cases today, 94 of them for DSPy; the other 128 must all remain. `Scripted.bind_tools` must stay (`evals/test_confirm.py:55`), because LangChain calls it; only its DSPy parts go.
- **Constraints:** never run plain `pytest`: other test files call paid models.

### M1/T2 notes

- **Constraints:** make the temporary environment outside the project. Afterwards run `.venv/bin/python -m pip uninstall -y dspy`; leave its dependencies, since other packages may use them.

## Done when

- [ ] M1 demo passes and is accepted.
- [ ] R1 the LangChain agent is the only one, and the old setting is ignored
- [ ] R2 a new install has no DSPy, and the free tests pass there
- [ ] R3 all 128 LangChain cases remain and none fail
- [ ] R4 the README does not mention DSPy
- [ ] R5 the comparison, saved conversations and "langchain" names are kept

## Decisions

- D1: Keep the DSPy results in the improvement log, with a note that it was removed, because they are the evidence for choosing LangChain.
- D2: Keep the saved DSPy conversations and MLflow records because they cost money and the conversations are not in Git.
- D3: Keep "langchain" in run and version names because new results must line up with old ones.
- D4: Ignore the old "use DSPy" setting because an error would leave DSPy code behind.

## Open questions

None

## Progress

- 2026-12-27 M1/T1 Done — `AGENT_FRAMEWORK=dspy .venv/bin/python -m pytest -q -rs` on the four test files → 128 passed, 0 skipped; no DSPy left in `src` or `evals`; both scripts start (committed)
- 2026-12-27 M1 branch plan/remove-dspy/m1 → main, PR https://github.com/rajasekarm/agent-evals-101/pull/15
- 2026-12-27 M1/T3 Done — `grep -niE "dspy|AGENT_FRAMEWORK" README.md` → no output; `git diff --numstat IMPROVEMENT.md` → 4 added, 0 deleted (committed)
- 2026-12-27 M1/T2 Done — new environment from `requirements.txt`: `import dspy` → ModuleNotFoundError, four test files → 128 passed, 0 skipped; no DSPy left in `requirements.txt` or `.env.example` (committed)
- 2026-12-27 M1 Demo passed — only `IMPROVEMENT.md` mentions DSPy outside this plan; with `AGENT_FRAMEWORK=dspy` set, the four test files → 128 passed, 0 skipped; awaiting acceptance
