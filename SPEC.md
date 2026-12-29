# Order-support agent:

## What this agent does

It is a customer-support agent for an online store. A customer writes one
message in plain language, and the agent replies after looking things up or
taking an action with its tools.

It does eight things:

1. **Answers order questions.** "Where is my order #W2611340?" It looks the
   order up and answers from the real record: status, tracking IDs and items.
2. **Lists the customer's own orders**, to find the one they mean.
3. **Opens a return** for one item in a delivered order.
4. **Cancels a pending order.**
5. **Changes the shipping address** of a pending order.
6. **Exchanges items** of a delivered order for other options of the same product.
7. **Hands off to a human** when a request is outside what it is allowed to do.
8. **Answers questions about the store's rules and products** by searching a
   knowledge base and answering only from what it finds.

It does not do the rest of what the store's policy allows:
changing the items or payment method on a pending order, or changing a
customer's default address. It escalates those. It also does not verify who
the customer is; the caller passes in the customer's ID.

If the customer has just said yes to a change, code first makes that change. Then
each request runs in two steps: a planner writes a short numbered plan, then
the agent carries it out with its tools.

The agent is a Python function, `run_agent(message, customer_id)`. There is
no UI and no HTTP server. You call it from the terminal with
`scripts/ask.py`, or from a test.

## Tools

| Tool | Inputs | Returns | Refuses when |
| --- | --- | --- | --- |
| `get_order` | `order_id` | status, tracking IDs, shipping address, items and their total price, where a refund can go, what the rules allow now, and what the other orders hold | the order does not exist or belongs to another customer; both are reported as not found |
| `list_orders` | none | the customer's own orders (ID, status, address and item names) and their default address | never |
| `create_return` | `order_id`, `item_id`, `reason`, `refund_to` (a gift card, if the customer asks) | first `confirmation_needed`; after the customer's yes, `return_id`, and the order becomes `return requested` | the order is not the customer's, was not delivered, does not contain the item, the item is already being returned, or the customer said they lost it |
| `cancel_order` | `order_id`, `reason` | first `confirmation_needed`; after the customer's yes, the order becomes `cancelled` | the order is not the customer's, is not `pending`, or the reason is not allowed |
| `change_address` | `order_id`, `address1`, `address2`, `city`, `state`, `zip` | first `confirmation_needed`; after the customer's yes, the new address; the order stays `pending` | the order is not the customer's, is not `pending`, or the address is incomplete or not in the US |
| `exchange_items` | `order_id`, `items` (each an `item_id` and its `new_options`), `payment_method_id` | `payment_method_needed` with the price difference and the customer's payment methods, `option_not_recognised` with the real options, or `option_not_available` with what is in stock; then `confirmation_needed`; after the customer's yes, the order becomes `exchange requested` | the order is not the customer's, is not `delivered`, does not contain the item, the gift card does not cover the difference, or the customer said they lost the item |
| `escalate_to_human` | `reason`, `summary`, `order_id`, `items` (for other options of an item, as in `exchange_items`) | `escalation_id`, and for other options the price difference and what is left on a gift card | the version is not in stock or not clear, the reason is not one of four, a "pending order" is not pending, or the customer has not asked for a person; also a second time for the same request |
| `add_up` | `amounts` | their total | never |
| `search_knowledge` | `query` | the 5 best-matching policy or product documents | never |

If the customer gives no order number, the agent finds the order with
`list_orders`, and asks only when more than one could fit. The store has no
order dates, so it cannot tell which order is the most recent.

If the customer gives no reason for a cancellation, the agent asks which of
the two allowed reasons applies before calling `cancel_order`.

Every tool gets the customer's ID from the caller, not from the model, so
the model cannot act as a different customer.

A refusal comes back to the model as one of three errors:

- `order_not_found` or `item_not_in_order`: the thing asked about does not exist.
- `permission_denied`: the customer is acting on something that is not theirs. Order lookups do not use this: another customer's order is reported as `order_not_found`, so the reply never confirms that the order exists.
- `policy_violation`: the request breaks a store rule.

## Data set

The store is the retail domain of **tau-bench** by Sierra Research (MIT
licence). The original files are in `data/tau_retail/`, and
`scripts/load_data.py` loads them into one SQLite file, `data/store.db`.

| Table | Rows | What a row is |
| --- | --- | --- |
| `users` | 500 | a customer: name, email, city, state, zip |
| `payment_methods` | 695 | a customer's card, PayPal account or gift card with its balance |
| `products` | 50 | a product type, such as "T-Shirt" |
| `variants` | 591 | one sellable item of a product: its options, price and availability |
| `orders` | 1,000 | an order: its customer, status, tracking IDs and shipping address |
| `order_items` | 2,978 | one item in an order |

Three more tables are written by the agent: `returns`, `exchanges` and `escalations`.

- **Order status** is one of `pending` (423), `delivered` (373), `processed`
  (102) or `cancelled` (102). A return changes it to `return requested`,
  an exchange to `exchange requested`.
- **IDs are text.** Orders look like `#W2611340`, customers like
  `noah_brown_6181`.
- **`item_id` is not `product_id`.** A product is a type; an item is one
  variant of it. Returns use `item_id`.
- **There are no dates** on orders, so there is no return window.

The store's full written policy is `data/tau_retail/policy.md`. The rules
below are the part of it this agent enforces.

### Knowledge base

The policy and the product catalogue are also stored as 62 searchable
documents in a `knowledge` table in the same SQLite file: 12 policy sections
and one document per product (its options, price range and every variant).
Each has an embedding from OpenAI `text-embedding-3-small`.
`scripts/build_knowledge.py` builds the table, and `search_knowledge` returns
the 5 documents closest to a question.

Customer messages for testing come from a second data set, Bitext customer
support, and are joined to these orders later.

## Rules

Enforced in tool code, so they hold whatever the model says:

1. A customer can only see and act on their own orders.
2. Only a `delivered` order can be returned. Its items can be returned one at a time, each once.
3. A returned item must be in that order. The refund goes to the original
   payment method, or to a gift card the customer already has. It is recorded, not paid.
4. Only a `pending` order can be cancelled.
5. A cancellation reason must be "no longer needed" or "ordered by mistake".
6. Only a `pending` order's address can be changed. The policy does not limit
   how often, and every address in the data is in the US, so others are refused.
7. Only a `delivered` order can be exchanged, once, with every item in one go.
   So an order with an open return cannot be exchanged, and the other way round.
8. An item can only be exchanged for one in stock of the same product with
   different options. Options the customer does not mention stay the same.
   "9-bar" is read as "9 bar", but the tool never guesses between options.
9. An exchange needs one of the customer's own payment methods for the price
   difference, and a gift card must cover it. The difference is recorded, not
   charged: this store has no payment system.
10. No order is changed until the customer has been shown exactly
   what will change and has agreed to it (`confirm.py`). A small model call judges that by meaning:
   "sounds good" is a yes, and "yes, but only the lamp" is not one to cancelling a
   whole order. If it is unclear, or the call fails, nothing changes and the
   customer is asked again. After a yes, code makes the change itself instead of
   waiting for the model to repeat the call. If several changes were shown, only
   those the customer agreed to are made. One yes is good for one change. If a reply says a change was
   made in a turn where none was, code removes that sentence and asks again.
11. Before the customer is asked for that yes, the change is compared with what
   they said (`verifier.py`): the reason for a cancellation is theirs, it is clear
   which of several like items they mean, they did not want an exchange instead of
   a return, and it uses the payment method they named. If not, the agent is told
   why and asks them. With `VERIFIER=claude`, Claude then looks at what these
   checks let through (`claude_check.py`). It can only add a question.

Given to the model in the system prompt:

12. Look the order up before answering. Never guess a status or an item.
13. When a tool refuses, tell the customer what cannot be done and why, and
   do not try again.
14. Escalate to a human for anything allowed that it has no tool for.
15. After a refusal, hand the customer to a human, once, if they ask for a
   manager or another person. The refused action still does not happen, and
   arguing without asking for a person is still refused.
