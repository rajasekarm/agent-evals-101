# How the agent improved

The support agent's history from the first test until now: what each step found,
what was changed, and the score before and after. Add a row to the table and a
short section for every new step.

**How to read the scores**

- A *conversation* is one full chat between the agent and a customer played by a
  model. Code knows the right action for each one, so it can mark it right or wrong.
- **The scores compare only roughly.** Most runs used different conversations, and
  the scoring changed along the way. The exception is steps 3 and 5: they used the
  same 300 situations, so that change can be compared directly. Even then, the same
  test gives slightly different results each time, because models vary.
- *Manager cases*: the agent refused correctly, the customer asked for a manager,
  and the agent handed them over. Whether that was right was undecided until step
  12, so the table also shows the score with those counted as right.

## The scores

| Step | Test | Wrong actions | Right | Right, with manager cases counted as right |
| --- | --- | --- | --- | --- |
| 1 | First 24 conversations | 9 of 24 | 63% | 75% |
| 2 | 180 practice conversations | 56 of 180 | 69% | 77% |
| 3 | 300 conversations, original instructions | 107 of 300 | 64% | 74% |
| 5 | **The same 300**, after the first edit | 66 of 300 | 78% | 85% |
| 8 | 300 new conversations, after the loop's edits | 9 of 300 | 97% | 99% |
| 11 | 120 new conversations, with three new tools | 7 of 120 | 94% | 97% |
| 13 | 120 new conversations, with the manager rule | 7 of 120 | 94% | does not apply: now scored by the rule |
| 17 | **Harder:** 73 practice cases from tau2-bench | 27 of 73 | 63% | does not apply |
| 18 | Addresses, totals and the lost "yes" (same 73 cases) | 30 of 73 | 59% | does not apply |
| 19 | Fixes for what step 18 broke (same 73 cases, average of three runs) | 20 of 73 | 73% | does not apply |
| 20 | The same agent with DSPy (same 73 cases, average of three runs) | 22 of 73 | 70% | does not apply |

The improvement loop gives itself an exam: 120 conversations it never practised
on, run with the instructions before and after its edits. Manager cases are left out.

| Step | Loop run | Exam failures before | After | Cost |
| --- | --- | --- | --- | --- |
| 4 | Run 1 | 31 | 22 | $2.00 |
| 7 | Run 2 | 21 | 1 | $1.96 |
| 7 | Run 3, not used | 17 | 4 | $2.44 |

## The steps

### 1. First 24 conversations

The first simulated customers found 9 wrong actions. Most were handing a customer
to a human when the request should be refused, and one was cancelling an order for
a made-up reason. Reading the chats also showed that a customer could not return
two items from one order.

### 2. Scaling up to 300

180 conversations were for practice and 120 were kept hidden, so that later edits
could be tested on conversations nobody had tuned on. Code found 56 wrong actions
in the practice set, and reading the chats found 2 ignored questions. The biggest
group was handing a request to a human too early, or more than once.

### 3. A baseline: 64% right

300 new conversations with the original instructions, recorded in Langfuse so each
step can be read. 107 were wrong. This is the "before" for step 5.

### 4. The improvement loop, run 1

The loop (`evals/tools/improve.py`) finds the biggest group of failures, asks Claude for
one small edit to the instructions, tests it, and keeps it only if it helps.

- **Kept:** an exchange is only for another option of the same product. The
  planner's instructions had an example, "there is no tool for exchanges, so
  escalate", and it was making the agent hand over swaps that break the rules.
- **Dropped:** hand over each request only once. It cut practice failures from 30
  to 10, but another group went from 3 to 7, probably by chance.

### 5. The same 300 again: 78% right

With only that one edit, wrong actions went from 107 to 66. Swaps for a different
product went from 24 wrong to 2.

### 6. Fixing the loop itself

The loop had thrown away a good edit because of bad luck. Now, when another group
looks worse, it tests that group again with both versions before deciding. It also
plans with a more realistic price per edit, so it can try more of them.

### 7. The improvement loop, run 2

- **Kept:** hand over each request only once. Practice failures went from 31 to 6.
- **Kept:** never relabel a cancellation reason. "It is cheaper elsewhere" must not
  become "no longer needed". Practice failures went from 6 to 2.

A third run, started from the older instructions, reached 4 exam failures. It still
allowed some wrong cancellations, so run 2's version was kept.

### 8. 300 new conversations: 97% right

9 were wrong, and 5 of those were manager cases. The other 4 pointed to the next
fixes, such as refusing a valid swap for a different watch band.

### 9. Moving the important rules into code

Instructions make a mistake rare. Code can make it impossible.

- **In code:** nothing is cancelled or returned until the customer has seen exactly
  what will change and has said yes.
- **In code:** several items from one order can be returned, each once.
- **In the instructions:** a swap can be for any option of the same product, not
  only its size or color.

### 10. Three new tools

List my orders, change address and exchange item. Until then the agent had to ask
for an order number, and hand address changes and exchanges to a human. The rules
are in code, and changes need the customer's yes.

### 11. Testing the new tools: 94% right

All 8 safety scenarios passed. 7 of 120 conversations were wrong, 3 of them manager
cases. Listing orders and changing addresses had no failures. Exchanges were right
in 5 of 8: twice the tool said "out of stock" because the agent wrote "9-bar" and
the store writes "9 bar", and once another brand was treated as another product.

### 12. Spelling in exchanges, and the manager rule

- The exchange tool accepts small spelling differences. If it is not clear which
  option is meant, the agent gets the real options and is told to ask.
- The manager rule is decided: after a refusal, a customer who asks for a manager or
  another person is handed over, once. The refused action still does not happen.
  Keeping them from a manager now counts as wrong.

### 13. Testing step 12: 94% right

All 8 safety scenarios passed, and 7 of 120 conversations were wrong. The score
looks the same as in step 11, but the rule changed in between. Scored by the new
rule, step 11 had 15 of 120 wrong (88% right), so this is an improvement.

- **Manager rule:** all 14 refused customers who asked for a manager were handed
  over, once. But the agent also handed over 3 who only kept arguing. That is now
  the biggest group of failures.
- **Exchanges:** 7 of 8 were right, up from 5 of 8. In the failed one, the customer
  wrongly said that a different color is not allowed. The agent believed it and
  handed over instead of making the exchange.
- **The other 3:** handing over the same request twice, refusing a return because no
  refund method was given, and offering to return the wrong item. The last one
  changed nothing, because the customer has to say yes first.

### 14. Fixing the early handovers

- In all 3 early handovers the planner had said to refuse, but the agent handed over
  anyway. The agent's instructions now say that asking it to reconsider, review the
  rule or find some way is not asking for a person.
- The exchange tool now accepts every kind of dash, so "55–75 lb" is "55-75 lbs".

### 15. LangChain or DSPy? About the same

A second version of the agent uses DSPy's ReAct loop instead of LangChain's
`create_agent`. Everything else is shared. Both took the same exam of 120 new
conversations.

| | LangChain | DSPy |
| --- | --- | --- |
| Right actions | 113 of 120 (94%) | 114 of 120 (95%) |
| Safety scenarios passed | 8 of 8 | 8 of 8 |
| Handed over too early | 5 | 0 |
| Tried a return the store refuses | 1 | 2 |
| Did not hand over when it should | 0 | 2 |
| Other | 1 | 2 |

One conversation more or less is luck, so this is a tie. Two failures are also
debatable: a LangChain customer did say "please escalate", and a DSPy customer did
ask to cancel before changing their mind. Neither version changed an order wrongly.

- **Step 14 did not fully work.** LangChain still hands over some customers who only
  argue. In one of the five it also said it had handed over before it had.
- **The trial paid off.** In the first 14 conversations DSPy often replied before
  using a tool, and one customer who said yes was told that returns are unavailable.
  Now the model must call a tool every round, and it did not happen again.
- About half of the exam first stopped at OpenAI's rate limit, because both versions ran at
  once. Those conversations were run again from the start.

LangChain stays the default: the score is the same and it needs less code. DSPy's
main strength, improving the prompts automatically, has not been tried here.

DSPy was removed on 2026-12-27. LangChain is the only version now.

### 16. Handovers decided in code, not yet tested with the real model

Step 15 showed that the instruction from step 14 only partly worked. LangChain still
handed over 5 customers early.

- **In code:** a handover needs one of four reasons, and code checks them. The customer
  asked for a person, or wants one of three changes the store allows but the agent has
  no tool for. Arguing is not on the list. One of the three, a new default address, is
  the agent's word only.
- **In code:** if the customer names a product that is not in the order, the agent
  cannot offer to return a different item instead.
- **As a reminder:** every order lookup now also says what the rules allow for it.
- **A scoring mistake:** 2 of those 5 customers had asked for a person, for example
  "Please escalate or recheck", and the scoring missed it. Corrected, LangChain's
  score in step 15 is 115 of 120. DSPy's stays at 114.
- An attempt that code blocks still counts as a failure. The report marks it.

### 17. A harder test: cases people wrote, 63% right

Our own test had become easy: one request per conversation, from 14 situations. So the
agent, with step 16's changes, met 73 of tau2-bench's retail cases (`evals/tools/tau.py`). These
customers want several things, change their minds and ask for facts. Another 39 cases are a
hidden exam that has not been run. The run cost $0.56.

| Group | Right |
| --- | --- |
| The agent has every tool | 37 of 54 (69%) |
| Part of the request needs a tool it lacks, so it must hand that part over | 9 of 19 (47%) |

All 27 failures were read:

| Cause | Cases |
| --- | --- |
| It cannot see any address, so "send it to the address on my other order" fails | 8 |
| It misread a rule or its own search result, such as refusing a laptop swap as "a different model" | 5 |
| The customer said yes, and it then said it could not do it | 3 |
| It added up prices wrongly, or said it could not | 3 |
| Debatable: the simulated customer left its script, or the expected answer does not fit this store | 8 |

The score counts all 27 as wrong.

### 18. Addresses, totals and the lost "yes": 59%, no better overall

Three of the causes in step 17, 14 of the 27 failures, changed for every conversation:

- **Addresses:** an order lookup now shows where the order ships to, and the order list
  shows the customer's default address. Both only ever show the signed-in customer's own.
- **Totals:** an order lookup shows the total of its items, and a new tool adds up amounts.
  The instructions say to use it, but code does not force the model to.
- **After a yes:** code now makes the change the customer agreed to. Before, the model had to
  repeat the call, and sometimes said it could not. If the customer may mean only one of
  several changes, it is still left to the model.
- **Not fully covered:** when the agent asks "shall I?" in its own words, code has nothing to
  carry out. Two of the three lost yeses were like that. The instructions now say to call
  the tool then.

Replaying every saved conversation that has a confirmation: code would have made exactly
the 353 changes the model made after a yes, plus 4 the model had dropped, and no others.

**Tested on the same 73 practice cases: 43 right, against 46 before.** All tools 32 of 54 (was 37),
missing tool 11 of 19 (was 9). 13 cases were fixed and 16 that passed now fail. One run each, so
a difference of 3 is within luck, but it is not an improvement. $0.56. All 8 safety scenarios pass,
and every address shown in the 73 conversations was the customer's own.

| Fix | Failures it aimed at | Fixed | Still failing |
| --- | --- | --- | --- |
| Addresses | 8 | 5 | 87 (looked only in pending orders), 104 (the address part now works), 110 (changed the wrong order) |
| Totals | 3 | 1 | 59 and 76 (the totals are now right, other parts fail) |
| Lost "yes" | 3 | 3 | none |

New problems:

- **It said a change was made when it was not (8 and 99).** The instructions now say the change "is
  made for you", which is the likely cause: it never happened in the run before. Worse than a lost yes: the customer
  thinks it is done. This came with step 18 and must be fixed before merging.
- **It gave up after a yes to its own question (23, twice in one conversation).** Same new wording.
- **It could not say where a refund goes (48, 84, 92),** so the customer did not confirm. The policy
  says: the original payment method, or an existing gift card.
- **It did not offer a human for an item change on a pending order (20, 21, 85).**

### 19. Fixing what step 18 made worse: 73%

- **A false "done":** code now tells the model when nothing was changed, and removes a sentence
  that says a change was made when none was. It then shows the open question again. Replayed on
  the saved conversations: 912 turns in which nothing was changed, 2 replies corrected, and those
  are the 2 false ones (8 and 99). It is a list of English phrases, so an unusual wording can still
  get through, and it does not look at a turn in which another change was made.
- **The instruction behind it** no longer says a change "is made for you". It says a change is
  done only when a tool result says so.
- **Refunds:** an order lookup shows where a refund can go, and a return records it: the original
  payment method, or a gift card the customer already has. Code refuses anything else.
- **Handover:** a customer who asks to "exchange" an item of a pending order means a change of its
  options. The order lookup and the instructions now say to hand that over at once.

29 of the 73 cases changed result between the two runs, so a single run cannot tell a small gain
from luck. Three runs per case would show more.

**Tested three times on the same 73 cases with LangChain: 50, 56 and 53 right,** against 46 and 43
before. All tools 38, 44 and 41 of 54; missing tool 12 of 19 each time. $2.13 for the three.

- No false "done" was seen in the failed runs of cases 8 and 99. Each was right in only one run of three.
- The refund cases (48, 84, 92) and case 23 were right every time.
- Handover: case 20 was right every time, 85 twice, 21 never.
- **New:** case 8 crashed once. A runaway reply of about 130,000 tokens left a tool call unanswered.
  Not fixed yet.

### 20. LangChain against DSPy: about the same

The same agent, rules, tools and 73 cases, three runs each. Only the loop that calls the tools differs.

| | LangChain | DSPy |
| --- | --- | --- |
| Right, each run | 50, 56, 53 | 53, 49, 51 |
| **Average** | **53 of 73** | **51 of 73** |
| Average, all tools (54) | 41 | 38 |
| Average, missing tool (19) | 12 | 13 |
| Right in all three runs | 43 cases | 41 cases |
| Never right | 12 cases | 12 cases |
| Cost of three runs | $2.13 | $1.64 |

- **The gap of 2 is within luck:** one framework's own runs differ by up to 6.
- **10 cases fail every time with both:** 5, 21, 44, 45, 52, 59, 76, 87, 88 and 109. The framework is
  not the cause there, so these are the ones to read next.
- **LangChain did better on 17, 32, 35, 82 and 83** (by two runs of three). In 82 and 83 the customer
  wants to return the more expensive of two tablets. In all five failed DSPy runs the agent never looked
  at the order holding the other tablet, and returned the cheaper one. LangChain looked every time.
- **DSPy did better on 8:** three of three, against one of three.
- One conversation failed to finish in each set and counts as wrong: 8 with LangChain (the runaway
  reply), and 46 with DSPy (OpenAI's usage filter refused the prompt; it was right in the other two runs).
- LangChain's cost includes about $0.16 for the runaway reply.
- These costs were first given as $1.87 and $1.49. OpenAI charges 1.25 times the input price for text it
  writes to its cache, and the scripts counted it at the plain price. The costs in earlier steps are too
  low in the same way. The scripts are fixed.

LangChain stays the default.

DSPy was removed on 2026-12-27. LangChain is the only version now.

### 21. A verifier did not raise the score, and the first tau2-bench exam

The verifier checks that a change is what the customer asked for, before they are asked to say yes.
First come code rules (`verifier.py`). With `VERIFIER=claude`, Claude Haiku 5.5 then looks at what the rules let
through (`claude_check.py`). LangChain and Luna, on the 73 practice cases:

| | No verifier | Code rules | Code rules and Claude |
| --- | --- | --- | --- |
| Right, each run | 50, 56, 53 | 56, 53, 51 | 53 |
| **Average** | **53** | **53** | **53** |
| Average, all tools (54) | 41 | 41 | 40 |
| Average, missing tool (19) | 12 | 13 | 13 |

- **The rules rarely spoke up:** in 9 of 219 conversations, and 6 of those ended right. Case 45 went from
  never right to right in two runs of three.
- **Claude objected in 4 of 73, and 3 of those ended wrong.** Two of the three (57 and 82) had been right
  in at least 5 of the 6 earlier runs. One run is too few to say that Claude caused it.
- On three saved runs, 41 of 219 conversations held a wrong change. The rules catch 7, Claude 6 more,
  and 28 pass both.
The setup for the exam was chosen from these scores alone: the code rules, because they are free and do no
visible harm. Claude's check stays in the code, off by default.

**The hidden exam, taken once** (39 cases, code rules, $0.30):

| | Exam | Practice, code rules |
| --- | --- | --- |
| All tools | 8 of 18 (44%) | 75% |
| Missing tool | 12 of 21 (57%) | 67% |
| **Total** | **20 of 39 (51%)** | **73%** |

The exam holds more of the harder missing-tool cases, but that is not the reason for the gap: the agent did
much worse where it has every tool. The likely reason is that the fixes were made by reading practice
failures. With only 18 such cases, luck plays a part too. This is the score to compare later exams with.

### 22. Fixing the known problems: from 53 to 60 of 73

We read the practice cases that failed in every run, and one more that failed in half of them. Three were
mostly the test's doing, so we left those. The others came down to a few causes, each fixed in code where we could:

| Cause | Cases | Fix |
| --- | --- | --- |
| Handed over without looking at stock or price | 88, 76, 44, 21 | `escalate_to_human` checks both. What is not in stock is not handed over, and the price difference and gift card balance come back with the handover. |
| Took the default address for the new home | 109, 110 | If the customer moved and has several addresses, the verifier has the agent ask which one is new. |
| Never opened the order with the address | 87 | `list_orders` shows where each order goes. |
| Opened a return for a lost item | 31, 32 | Refused, for exchanges too. |
| Said an item was not there, though another order had it | 31 | `get_order` also lists what the other orders hold. |
| Showed the question twice | many | Code removes the model's own copy. |
| Called another type a different product | 45 | One line in the instructions: only the tool decides that. |

**Our own rule:** the store's policy does not mention lost items. We refuse, because a return has to be sent back.

**Checked for free** by running the 876 saved practice conversations through the new code:

- The lost-item rule stopped 9 returns, all of them wrong.
- The address question came up 19 times: 17 wrong changes, and 2 right ones that would cost one extra question.
- 47 replies showed the question twice. Now 1 does.
- All 17 item changes that tau2-bench expects are still handed over.

This shows what the code stops, not what the agent then does. So we ran the practice cases twice more:

| Agent | Right, of 73 | Average | Cost of a run |
| --- | --- | --- | --- |
| Before the verifier | 50, 56, 53 | 53.0 | $0.62 |
| With the verifier's code rules | 56, 53, 51 | 53.3 | $0.56 |
| With these fixes | 59, 60 | 59.5 | $0.77 |

A third run of the same version, not part of this test, got 65.

**The fixes worked:** nine of the ten cases they aimed at were right in both runs (21, 31, 32, 44, 76, 87, 88, 109, 110).
Case 45 still fails: the agent picks the wrong one of two canister vacuums.

**Some cases got worse.** 43 went from always right to right once in three runs, and 103 from half to never. In both
the agent did not open the order whose tracking number the customer wanted. The likely cause is our own change: the
list of orders now shows so much that the agent sometimes does not open the order. 12, 17, 47, 93, 99 and 107 also
failed more often. In the ones we read, it hung on what the simulated customer said or picked, so that may be chance.

The practice cases are the ones we fixed, so this score is flattering. The exam was not run.

### 23. 60 new cases

`evals/tools/new_cases.py` makes 20 situations with three customers each, from store customers tau2-bench never uses. 40 cases
are for practice and 20 are set aside. The right answers come from the store's data. Free tests show that the store
allows each one, that doing it scores as right, and that doing nothing or one change too many scores as wrong.

The 20 have the same situations as the 40, so they show whether a fix works for other customers, not for other problems.

### 24. The new cases: 33 of 40, and two more fixes

With the fix for the old suite (the agent took "Suite 993" along to a new street), one run of the 40 practice cases got
33 right, and tau2-bench case 22 was right too. All 41 cost $0.26. The 20 set aside were not run. Of the 7 failures, one is
clearly the agent's: it added two orders up instead of giving the total of one. In the other 6 the simulated customer
strayed from its instructions, and in 3 of those the agent could also have done better.

Two problems were then fixed, tested for free only:

- **"Already with a human", when it was not:** after one handover, a customer who asked for a person about another order was
  told so, and nobody got the request. Code now compares the orders. The customer must have asked again since the last handover.
- **Tracking numbers (43, 103):** the agent said a cancelled order has none, without looking. The planner wrote that too. The
  list of orders now shows tracking numbers, and both prompts say to look. In 43 it picked one of two orders that fitted:
  now it should answer for each.

The prompts' part can only be proven with the real model, and that has not been run.

### 25. A yes is judged by meaning

The customer's yes was a list of phrases, so "sounds good" and "perfect, go ahead" were not understood and the agent had
to ask again. Now a small model call gets the question and the reply, and says which of the changes shown the customer
agreed to. It is made only when a change is waiting for a yes. Code still guards the rest: the change must have been
shown just before, one yes is good for one change, a number that was not in the question is not a yes, and a failed or
unclear judgement changes nothing. With two changes shown, "go ahead, but only the bed" now makes that one.

Free tests cover what the code does with a judgement. How well the real model judges is for the 33 labelled replies in
`evals/tests/test_yes.py`, and that has not been run.

## What we learned

1. **Read the failures before fixing.** One misleading example in the instructions
   caused the biggest group of wrong swaps.
2. **Test on conversations you did not tune on.** That is what the exam is for.
3. **Do not trust one small test.** A good edit was dropped once because of luck.
4. **Put rules that must never break in code,** and leave judgement to the model.
5. **New features bring new failures.** The score dipped after the three new tools,
   and the test showed exactly where.
6. **Run it more than once.** The same agent scored from 50 to 56 on the same cases.
