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
| Orchestration | A LangGraph workflow around the agent |
| Model | OpenAI, `gpt-5.6-luna` by default (set `AGENT_MODEL` to change it) |
| Store data and policy | tau-bench retail: 500 users, 50 products, 1,000 orders |
| Customer messages | Bitext customer support (Hugging Face) |
| Database | SQLite, for the store, the traces and the vectors (sqlite-vec) |
| Eval metrics | DeepEval, plus our own database outcome check |
| Test runner | pytest |
| CI | GitHub Actions |

## What is evaluated

Seven things, from the most certain to the most judgment-based. None is
built yet.

| What | The question | How it is measured | Status |
| --- | --- | --- | --- |
| Task outcome | Did the request end in the right state? | Compare the database and the escalation flag with the scenario's expected outcome | Planned |
| Tool use | Did it call the right tools with the right arguments? | DeepEval Tool Correctness and Argument Correctness | Planned |
| Whole-run completion | Was the customer's request actually handled? | DeepEval Task Completion | Planned |
| Our own failure modes | Does the agent make the mistakes found in its traces? | Read 50 traces, name 4 to 6 failure modes, turn each into a DeepEval G-Eval judge checked against hand labels | Planned |
| Retrieval | Did the right policy or product text come back? | Recall@5, precision@5 and MRR on 40 hand-labeled questions; DeepEval Contextual Recall and Precision | Planned |
| Grounding | Does the answer stick to what was retrieved? | DeepEval Faithfulness and Answer Relevancy; a check that cited documents were retrieved | Planned |
| Regressions | Did a change make the agent worse? | The whole suite on every pull request | Planned |

What exists today: the agent with three tools and the store data. There are
no unit tests in this repo by design; it is for learning evals only.

Every row above needs two things that are not built yet: the 75 test
scenarios (real customer messages joined to real orders, each with an
expected outcome) and traces of every run saved to SQLite. All eval code
goes in `evals/`.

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
prompts/system.md          system prompt, including the policy rules
data/tau_retail/           db.json and policy.md from tau-bench (see NOTICE.md)
scripts/load_data.py       tau-bench JSON -> SQLite
scripts/ask.py             send one message to the agent from the terminal
src/customer_support_agent/db.py      SQLite connection, schema, and loading the store
src/customer_support_agent/store.py   tool logic as plain functions (no LLM), with the rules
src/customer_support_agent/agent.py   the LangChain agent and the LangGraph workflow that runs it
evals/                     all eval code: scenarios, checks, metrics and judges (empty for now)
```

## Data credit

Store data and policy: tau-bench by Sierra Research, MIT licence.
See `data/tau_retail/NOTICE.md`.
