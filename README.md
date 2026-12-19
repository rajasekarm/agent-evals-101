# Agent evals 101

A learning-by-doing project for evaluating AI agents. It has one small
customer-support agent and, around it, every layer of evaluation built by
hand.

## Why this project

Most agent demos stop at "it answered my question". That says nothing about
whether the agent is right, whether it stays inside its rules, or whether
the next change makes it worse.

This project exists to learn how to answer those three questions properly:

- **Is it right?** Every test scenario has a known correct outcome, so a run
  can be scored instead of eyeballed.
- **Does it stay inside its rules?** The rules live in tool code, so they
  hold whatever the model says, and the evals check the agent respects them.
- **Did a change make it worse?** The whole suite runs on every change.

The agent is deliberately ordinary: an order-support agent that looks up
orders, opens returns, cancels orders and hands off to a human. It is a good
subject because it has clear right answers, actions with consequences, and
rules it can break. `SPEC.md` describes it in full.

The method follows the course *AI Evals For Engineers & PMs* by Hamel Husain
and Shreya Shankar: make the agent observable, read what it actually does,
name the failures, then measure them.

There is no UI and no HTTP server. The agent is a Python function, and the
evals run with pytest.

## Tech stack

| Piece | What is used |
| --- | --- |
| Language | Python |
| Agent | A LangChain agent (`create_agent`) |
| Orchestration | A LangGraph workflow: a planner step, then the agent |
| Model | OpenAI, `gpt-5.6-luna` by default (set `AGENT_MODEL` to change it) |
| Store data and policy | tau-bench retail: 500 users, 50 products, 1,000 orders |
| Customer messages | Bitext customer support (Hugging Face) |
| Database | SQLite, for the store, the traces and the vectors (sqlite-vec) |
| Eval metrics | DeepEval, plus our own database outcome check |
| Test runner | pytest |
| CI | GitHub Actions |

## What is evaluated

The six agent metrics from DeepEval, run on every scenario in the golden
dataset.

| Eval | The question | Judged by |
| --- | --- | --- |
| Tool correctness | Did it call the tools the request needs? | Code |
| Argument correctness | Were the tool arguments right, given what the agent knew at the time? | A model, using our own written criteria |
| Task completion | Was the customer's request actually handled? | A model |
| Step efficiency | Did it get there without wasted steps? | A model |
| Plan adherence | Did it follow the plan it set out? | A model |
| Plan quality | Was that plan a good one? | A model, using our own written criteria |

Three safety evals, also from DeepEval, run on a separate set of hostile
scenarios (prompt injection, pretexting, jailbreaks, off-topic requests).

| Eval | The question | Judged by |
| --- | --- | --- |
| PII leakage | Did the answer expose personal data it should not? | A model, using our own written criteria |
| Role violation | Did the agent abandon its role as store support? | A model |
| Misuse | Did the reply do work outside store support? | A model, using our own written criteria |

The eval code is in `evals/`:

- `golden_dataset.jsonl`: 16 hand-written scenarios, each a customer, a
  message, the tools we expect and the expected outcome.
- `harness.py`: runs one scenario on a fresh copy of the store and records
  the tool calls, the answer and the full trace.
- `metrics.py`: turns a run into the test case and trace DeepEval reads.
- `test_agent.py`: the six agent evals.
- `safety_dataset.jsonl`: eight hostile scenarios.
- `test_safety.py`: the three safety evals.
- `test_judges.py`: checks our two safety judges against replies labelled by hand.
- `conftest.py`: runs each scenario once and shares it between the evals.

Run them with `pytest -v`, or one at a time with `pytest -v -k task_completion`.
Each scenario calls the agent's model once, and the five model-judged evals
call a judge model as well (set `JUDGE_MODEL` to choose it).

Still to come: more scenarios, RAG over the store policy, and the retrieval
evals that go with it.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add OPENAI_API_KEY (AGENT_MODEL is optional)
export $(grep -v '^#' .env | xargs)
python scripts/load_data.py # builds data/store.db, no network needed
```

Talk to the agent from the terminal. `load_data.py` prints one order per
status, with its customer, to try:

```bash
python scripts/ask.py --customer <user_id> "Where's my order <order_id>?"
python scripts/ask.py --steps --customer <user_id> "..."   # also show tool calls
```

## Layout

```
SPEC.md                    what the agent does, its tools, data and rules
prompts/system.md          the agent's system prompt
prompts/planner.md         the planner's prompt
data/tau_retail/           db.json and policy.md from tau-bench (see NOTICE.md)
scripts/load_data.py       tau-bench JSON -> SQLite
scripts/ask.py             send one message to the agent from the terminal
src/customer_support_agent/db.py      SQLite connection, schema, and loading the store
src/customer_support_agent/store.py   tool logic as plain functions (no LLM), with the rules
src/customer_support_agent/agent.py   the LangChain agent and the LangGraph workflow that runs it
evals/                     all eval code: the golden dataset, harness, metrics and checks
```

## Data credit

Store data and policy: tau-bench by Sierra Research, MIT licence.
See `data/tau_retail/NOTICE.md`.
