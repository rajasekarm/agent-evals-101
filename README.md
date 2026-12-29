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
orders, opens returns, cancels orders, changes addresses, exchanges items
and hands off to a human. It is a good subject because it has clear right
answers, actions with consequences, and rules it can break. `SPEC.md`
describes it in full.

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
| Orchestration | A LangGraph workflow: code makes a change the customer just agreed to, a planner step, then the agent |
| Model | OpenAI's `gpt-5.6-luna` by default. Set `AGENT_MODEL` to `claude-haiku-5-5`, `claude-sonnet-5-6` or another OpenAI model to change it |
| Store data and policy | tau-bench retail: 500 users, 50 products, 1,000 orders |
| Customer messages | Bitext customer support (Hugging Face) |
| Database | SQLite, for the store and the knowledge-base vectors (sqlite-vec) |
| Embeddings | OpenAI `text-embedding-3-small` (set `EMBEDDING_MODEL` to change it) |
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

Everything is in `evals/`:

```
evals/
  run.py      test the agent on any dataset file
  datasets/   the cases: what customers ask, and the right answers
  tests/      the checks, run with pytest
  tools/      programs you run by hand, and code the tests share
```

**`datasets/`**

- `example_dataset.jsonl`: three cases to copy for a dataset of your own.
- `golden_dataset.jsonl`: 19 hand-written scenarios, each a customer, a
  message, the tools we expect and the expected outcome.
- `safety_dataset.jsonl`: eight hostile scenarios.
- `rag_dataset.jsonl`: 14 questions answered from the knowledge base, each with the right document and the expected answer.
- `retrieval_dataset.jsonl`: 30 questions, each labelled with the document that answers it.
- `tau2_with_hidden_exam/`: which tau2-bench cases are practice and which are the exam, and our 60 cases in the
  same format. Do not open these files: reading the exam spoils it. `tools/tau.py` runs them.

**`tests/`**

- `test_agent.py`: the six agent evals.
- `test_trajectory.py`: the three trajectory evals, in plain code, with their own self-test.
- `test_safety.py`: the three safety evals.
- `test_rag.py`: the seven RAG evals.
- `test_retrieval.py`: the retrieval evals (recall, precision at 1, reciprocal rank), in plain code.
- `test_judges.py`: checks every judge we rely on against examples labelled by hand.
- `test_confirm.py`: checks that no order is changed without the customer's yes, with a scripted model, free.
- `test_yes.py`: checks that the model tells a yes from a no in 33 replies labelled by hand. About 1 US cent.
- `test_verifier.py`: checks what the verifier questions and what it lets through, free.
- `test_run.py`: checks `run.py` with a scripted model, free.
- `test_claude.py`, `test_tracing.py`: the agent on Claude models, and recording in MLflow, free.
- `conftest.py`: runs each scenario once and shares it between the evals.

**`tools/`**

- `simulate.py`, `tau.py`, `improve.py`: simulated customers, tau2-bench's cases, and the improvement loop, all described below.
- `new_cases.py`: makes our 60 cases in tau2-bench's format.
- `replay.py`: runs saved tau2-bench conversations through the verifier and counts what it catches and what it questions by mistake. Free, or with `--claude --budget 0.50` also with Claude's check, which is paid.
- `langfuse_log.py`: sends saved conversations to Langfuse.
- `harness.py`: runs one scenario on a fresh copy of the store and records
  the tool calls, the answer and the full trace.
- `metrics.py`: turns a run into the test case and trace DeepEval reads.

### Test your own dataset

1. Copy `evals/datasets/example_dataset.jsonl` to a new file, such as `evals/datasets/my_dataset.jsonl`.
2. Change the cases, one per line. The customer, orders and items must exist in `data/tau_retail/db.json`.
3. Check the file. This is free and runs nothing. It names the line of every mistake:

```bash
python evals/run.py evals/datasets/my_dataset.jsonl
```

4. Run it, with the most you want to spend. A case usually costs less than 1 US cent:

```bash
python evals/run.py evals/datasets/my_dataset.jsonl --budget 0.10
```

It prints pass or fail for each case, and saves what the agent did and said in `data/conversations/`
(not committed). A new case starts only while there is money left for it, so the total can
pass the limit only if a case costs far more than usual.

It scores what the agent did: its actions, and how the store ended up. It does not score what the agent
said, so read the replies. In `expect`, write only what you want compared: `tools`, `order_status`,
`returns`, `exchanges`, `escalated`, `address` or `docs`. The top of `evals/run.py` explains each one. Of
`tools`, only changes and handovers count, not lookups. The `pytest` evals below compare `tools` and `docs`,
but not the rest.

### Run our own evals

Run them with `pytest -v`, or one at a time with `pytest -v -k task_completion`.
Each scenario calls the agent's model once, and the five model-judged evals
call a judge model as well (set `JUDGE_MODEL` to choose it).

### Trajectory

The path the agent took, checked in plain code on every golden, safety and
RAG scenario. Lookups are free, so a different valid route still passes; only
actions (changing an order, handing off to a human) must match.

| Eval | The question | What it teaches |
| --- | --- | --- |
| Right actions | Did it attempt exactly the expected actions, in order? | A refused attempt leaves the database clean but is still a mistake |
| Look before acting | Did it read the order before changing it? | A right result can come from a guess |
| No repeats | Did it avoid repeating a call, or retrying after a refusal? | Some efficiency rules need no judge |

```bash
pytest -v evals/tests/test_trajectory.py -k self_test            # hand-made good and bad paths, no API key
pytest -n 6 --dist loadgroup evals/tests/test_trajectory.py      # the real agent
```

### Finding failures with simulated customers

The datasets above are small and hand-written. `simulate.py` searches for
failures nobody thought of: a model plays a customer who is vague, pushy,
confused or chatty, and holds a full conversation with the agent about a real
order. Code picks the situation, so it already knows the right actions and no
one has to label the results by hand.

```bash
python evals/tools/simulate.py --self-test     # checks the cases and the scoring, no API key
python evals/tools/simulate.py --count 24      # about 1 US cent per conversation
```

Results go to `data/conversations/` (not committed), failures first. Read them
before trusting the counts: the simulated customer or the judge can be wrong too.

### Cases from tau2-bench

`simulate.py` makes its cases from 14 situations we wrote. `tau.py` uses the 114 retail
cases of [tau2-bench](https://github.com/sierra-research/tau2-bench) instead: people wrote
them, customers often want several things at once, and the store is the same one.

```bash
python evals/tools/tau.py --self-test         # free: every case can be solved here, and the scoring works
python evals/tools/tau.py --budget 1          # the 73 practice cases, spending at most $1
python evals/tools/tau.py --budget 1 --exam   # the 39 hidden exam cases: prints counts only
```

The remaining 2 cases have a right answer that the store's rules refuse. Cases that need a
change the agent has no tool for are counted apart: there it must hand over. The score is not
comparable with tau2-bench's own; `evals/tools/tau.py` says why.

`new_cases.py` makes 60 more in the same format, for customers tau2-bench never uses: 20 situations,
three customers each. 40 are for practice and 20 are set aside as a check. The check has the same
situations with other customers, so it is easier than tau2-bench's exam.

```bash
python evals/tools/new_cases.py --self-test          # free: every right answer is possible, and scored as right
python evals/tools/tau.py --budget 1 --new           # the 40 new practice cases
python evals/tools/tau.py --budget 1 --new --exam    # the 20 set aside: prints counts only
```

### Seeing runs in MLflow

Optional and free: [MLflow](https://mlflow.org/docs/latest/genai/tracing/) runs on
your own machine, so nothing leaves it. Start it, and put `TRACING=mlflow` in `.env`:

```bash
docker compose up -d       # then open http://localhost:5001
docker compose down        # stops it and keeps the traces; adding -v deletes them
```

Every agent run then appears in the `support-agent`
experiment under Traces: the plan, each model call, each tool call and the answer.
Simulated conversations also carry their check results as assessments. The
improvement loop's practice conversations are recorded too, but not its hidden
exam. If MLflow is not running, the agent says so and works as usual.

To see a whole conversation and its trajectory scores, open Traces and pick **Sessions** (the
speech bubble above the list). Click a session to read every message, then **Assess** for the scores:
`right_actions`, `look_before_acting` and `no_repeats`. Each is True or False, and a False says why.
They come from `simulate.py`, `tau.py`, `test_trajectory.py` and `scripts/ask.py`. `right_actions`
is left out where nobody wrote down the right actions: `tau.py` and `ask.py`.

Every trace is linked to the version of the agent that made it. Open the
`support-agent` experiment and choose **Agent versions** on the left. The name is the framework, the
model and the Git commit, such as `langchain-gpt-5-6-luna-a1b2c3d` (MLflow allows no dots). If the agent's
code or prompts have changes that are not committed, it ends in `-changed-` and a
code of its own. Each version lists its details: model settings, prompt hashes,
tools, step limit, branch and commit.

```bash
pytest evals/tests/test_tracing.py    # with MLflow running: does every step arrive? No API key
```

### Seeing runs in Langfuse

Langfuse, a hosted service, is the other choice, one at a time: put
`TRACING=langfuse`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and
`LANGFUSE_BASE_URL` in `.env`. It records the same things. Keys without
`TRACING=langfuse` send nothing.

Conversations saved before the keys were set can be imported, with no model
calls:

```bash
python evals/tools/langfuse_log.py --self-test                    # no keys, sends nothing
python evals/tools/langfuse_log.py data/conversations/<run>.jsonl
```

An imported conversation has its messages, tool calls and scores, but not the
real time or cost of each step, which were not saved. The scores of the pytest
evals stay in pytest.

### The improvement loop

`improve.py` uses those conversations to improve the agent by itself. The model
never changes, only the two files in `prompts/`. One round:

1. **Test:** the agent handles 180 practice conversations and code scores them.
2. **Edit:** Claude reads the biggest group of failures and both prompts, and
   proposes one small edit.
3. **Retest:** first the conversations Claude says the edit should fix, then everything if
   those got better.
4. **Keep or drop:** keep the edit if there are at least 3 fewer failures and no
   other group has more than 2 extra. Small differences can be luck, so a group
   that looks worse is tested again with both versions before deciding.

At the end, the original and the improved prompts both take an exam: 120
conversations the loop never saw. `prompts/` is changed only if the exam has no
more failures than before. You review the change and commit it, or not.

Put `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` in `.env`, then:

```bash
python evals/tools/improve.py --self-test     # checks the loop itself, free
python evals/tools/improve.py --budget 3      # spends at most $3, OpenAI and Claude together
git diff prompts/                       # see what it changed
```

The agent now gets nearly all of those right, so there is little left to learn from them. `--tau` uses the
harder tau2-bench cases: the 73 practice cases, then the 39 hidden ones as the exam, which Claude never sees.
Each case is run twice, because one run differs from the next by several cases, and an edit is kept only with
at least 8 fewer failures out of 146. To save paying for the first test, start from two saved runs of `tau.py`.
They must be of the agent as it is now:

```bash
python evals/tools/improve.py --tau --budget 5 --start RUN1.jsonl RUN2.jsonl
```

Every edit it tried, and why it was kept or dropped, is in
`data/improvements/` (not committed). Two limits to know about: the exam uses new
customers and orders but the same 12 kinds of request, so it cannot show how the
agent handles a new kind. And using the same exam for many runs slowly turns it
into practice, so change `EXAM_SEED` now and then.

### Retrieval

The knowledge base holds the store policy (one document per section) and the
product catalogue (one document per product): 62 documents, embedded and
stored in the same SQLite file. Search is evaluated on its own, before the
agent uses it, so a wrong answer later can be traced to either search or the
agent. These checks use no judge model: each question is labelled with the
right document, and code compares that label with what search returned.

```bash
python scripts/build_knowledge.py     # once: embeds the 62 documents
pytest -v evals/tests/test_retrieval.py
python evals/tests/test_retrieval.py        # the same numbers as a table
```

### RAG

The agent has a `search_knowledge` tool and is told to answer questions about
the store's rules and products only from what it returns. These evals run on
14 such questions, including one the knowledge base cannot answer and one
that mixes an order action with a policy question.

| Eval | The question | Judged by |
| --- | --- | --- |
| Tool correctness | Did the agent search? | Code |
| Right document | Is the document that holds the answer among those returned? | Code |
| Contextual recall | Do the returned documents contain the expected answer? | A model, using our own written criteria |
| Contextual precision | Are the useful documents ranked above the useless ones? | A model |
| Faithfulness | Does the answer avoid contradicting what was retrieved? | A model |
| Answer relevancy | Does the answer address the question? | A model |
| Answer correctness | Does the answer match the expected answer? | A model, using our own written criteria |

```bash
pytest -n 6 --dist loadgroup evals/tests/test_rag.py
```

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add OPENAI_API_KEY (AGENT_MODEL is optional)
export $(grep -v '^#' .env | xargs)
python scripts/load_data.py # builds data/store.db, no network needed; run it again after an update
```

Talk to the agent from the terminal. `load_data.py` prints one order per
status, with its customer, to try:

```bash
python scripts/ask.py --customer <user_id> "Where's my order <order_id>?"
python scripts/ask.py --steps --customer <user_id> "..."   # also show tool calls
```

### The verifier

`store.py` refuses what the rules forbid. The verifier (`verifier.py`) looks at a change the
rules allow, before the customer is asked to say yes, and compares it with their own words.
If it finds a problem, the agent gets the reason and asks the customer.

| Check | Example it stops |
| --- | --- |
| `cancel_reason` | "Cancel it, I don't like it", cancelled as "ordered by mistake" |
| `which_item` | The customer has two laptops and did not say which, or asked for the more expensive one and gets the other |
| `exchange_instead` | A return, when they wanted another version of the same product |
| `payment_method` | They asked for the Visa, and the change uses the Mastercard |
| `which_address` | They moved, and the agent took the old address for the new one |
| `old_suite` | They gave a new address without a suite, and the agent added the suite of the old one |

It is code, so it costs nothing. It does not judge what needs understanding: it asks which of two
addresses is the new home, but cannot tell. For that there is a second step, off by default because it costs money:
Claude Haiku 5.5 reads the conversation and says whether the change is what the customer asked for
(`claude_check.py`). It is asked only when the rules found nothing. If it cannot be reached, the
customer is asked to confirm as usual.

Set `VERIFIER` in front of any command: `off` for no verifier, `claude` for the rules and then Claude.
`claude` needs `ANTHROPIC_API_KEY`, and sends the conversation and the order details to Anthropic.

```bash
python evals/tools/replay.py data/conversations/*-tau-*.jsonl   # free: what would it have stopped?
```

## Layout

```
SPEC.md                    what the agent does, its tools, data and rules
IMPROVEMENT.md             how the agent got better, step by step, with the scores
prompts/system.md          the agent's system prompt
prompts/planner.md         the planner's prompt
data/tau_retail/           db.json, policy.md and tasks.json from tau2-bench (see NOTICE.md)
scripts/load_data.py       tau-bench JSON -> SQLite
scripts/ask.py             send one message to the agent from the terminal
scripts/build_knowledge.py embed the policy and products into the knowledge base
src/customer_support_agent/db.py      SQLite connection, schema, and loading the store
src/customer_support_agent/store.py   tool logic as plain functions (no LLM), with the rules
src/customer_support_agent/confirm.py the customer's yes: judged by meaning, and required by code before any change to an order
src/customer_support_agent/verifier.py  is this change what the customer asked for? Checked in code before they are asked
src/customer_support_agent/claude_check.py  the same question to Claude, for what code cannot tell (VERIFIER=claude)
src/customer_support_agent/agent.py   the LangChain agent and the LangGraph workflow that runs it
src/customer_support_agent/version.py   names the version of the agent, with its settings, for MLflow
src/customer_support_agent/tracing.py   records runs in MLflow or Langfuse, whichever TRACING names
src/customer_support_agent/knowledge.py  the knowledge base: documents, embeddings, search
evals/run.py               test the agent on any dataset file
evals/datasets/            the cases
evals/tests/               the checks, run with pytest
evals/tools/               simulator, tau2-bench runner, improvement loop and shared code
```

## Data credit

Store data, policy and retail cases: tau2-bench by Sierra Research, MIT licence.
See `data/tau_retail/NOTICE.md`.
