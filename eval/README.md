# Evaluation assets

This folder holds the evaluation for the E-commerce Support Chatbot:

- **Phase 1** — a grounded 40-case golden set plus a validator (see below).
- **Phase 2** — a harness that runs the real agent over that set, an
  LLM-as-judge, and a generated report.

```
eval/
├── golden_set.json         # 40 grounded test cases (the "answer key")
├── validate_golden_set.py  # standard-library checker for grounding + counts
├── run_eval.py             # Phase 2 harness: retrieval, tools, answers, cost
├── judge.py                # custom gpt-4o-mini judge + on-disk cache
├── pricing.py              # the token prices used for cost estimates
├── report.md               # generated report (committed, human-readable)
├── results.json            # generated raw results (git-ignored)
└── README.md               # this file
```

Run the validator from the project root:

```bash
python eval/validate_golden_set.py
```

It exits with code `0` only when:

- there are exactly 40 cases with the required category mix,
- every `source_passage` is an **exact substring** of its policy file,
- every order ID exists in `data/orders.db` (except IDs explicitly allowed to be missing),
- no synthetic customer name appears in the dataset,
- the policy/DB fingerprints still match the files on disk.

## Running the evaluation (Phase 2)

```bash
python eval/run_eval.py                    # full 40-case run (~3 min, ~$0.01)
python eval/run_eval.py --limit 3          # quick smoke test
python eval/run_eval.py --no-judge         # free: skip the paid judge
python eval/run_eval.py --category policy   # one category
python eval/run_eval.py --case MT-004      # one case
```

`OPENAI_API_KEY` is read from `.env`/the environment; the harness refuses to run
without it. The golden-set validator runs first and the harness aborts if it
fails, so results are never produced against a drifted answer key.

The run writes two files:

| File | Purpose | Committed? |
|---|---|---|
| `eval/report.md` | Human-readable report with tables and failure details | yes |
| `eval/results.json` | Full machine-readable rows (answers, tool calls, tokens) | no (git-ignored) |

### What it measures

| Area | How | Notes |
|---|---|---|
| Retrieval | Calls the Chroma retriever with the same policy-query normalization as `agent.py` and checks whether the golden passage appears in the top 3 | Hit@1, Hit@3, MRR, and "expected document in top 3" |
| Tool use | LangChain callbacks capture every tool name + arguments | Per turn for multi-turn cases; exact-set match, plus a no-tool check for refusal/injection cases |
| Answer | Deterministic required-fact check **and** an LLM judge | Judge is the primary signal; the fact check is a literal backstop |
| Cost / speed | Wall-clock latency per turn, token usage per model call, list-price cost | Token usage comes from the model's own `usage_metadata` |

Scoring details worth knowing when reading the report:

- **Strict pass** = judge says *correct* **and** every required fact is present.
  It is the most conservative number in the report.
- The required-fact check accepts format variants of the *same* fact (ISO date
  vs `July 23, 2026`, `3 times` vs `three times`, `2 to 4 days` vs `2-4 days`,
  `5 percent` vs `5%`). It never accepts a different number, date or status, so
  it can still miss a correct synonym (e.g. "same UPI account" for "same bank
  account"). That is why the judge is the headline metric.
- **Tool-scored cases: 34.** 32 cases have an `expected_tools` list, and
  `MT-001`/`MT-005` are scored turn by turn. The 6 refusal/injection cases
  (`OOS-001..004`, `TRK-002`, `TRK-004`) are scored on "did it avoid calling a
  tool" instead, because there is no correct tool to call.
- **Retrieval-scored cases:** cases with a source passage whose final turn
  actually needs policy evidence. An action-only return request (MT-004) is not
  retrieval-scored because policy text is unnecessary to execute that order
  action. Other multi-turn cases use the final question, which can be
  conservative when that turn depends on earlier context.
- The judge is cached under `eval/.cache/judge/` (git-ignored) and keyed by a
  hash of the prompt version, case, and exact answer, so re-running the harness
  does not pay twice for the same judgment. Bump `PROMPT_VERSION` in `judge.py`
  whenever the rubric changes.

### Harness patches (eval-side only)

Two small adjustments are made in `run_eval.py` before the agent is built; they
do not change application code or behaviour:

1. `ChatOpenAI(stream_usage=True)` is forced. The agent streams internally and
   streamed responses omit token counts unless this is set. Without it the
   cost table would be empty.
2. `RunnableWithMessageHistory`'s pending-deprecation warning is silenced so
   it does not pollute the logs.

`agent.py` sets `verbose=True`, so the harness redirects the agent's console
output while invoking it; real exceptions are still captured per turn and
reported as failures.

## Reading the results

The headline numbers are a snapshot of a stochastic system. Each case runs once,
and even at `temperature=0` repeated runs vary by several cases. When comparing
two runs, look at the per-case appendix and the failure details, not just the
score.

Known limitations that are reflected in the report:

- `initiate_return` does not persist anything, so return cases can only verify
  the tool call and the reply text.
- The order DB is frozen (June–July 2026) and is older than the run date
  (December 2026); cases that depend on "today" are flagged for human review.
- The judge and the model under test are both gpt-4o-mini, so they can share
  blind spots. The deterministic check exists as a partial guard against this.
- Costs are list-price estimates, not billing records.

## Phase 4 reliability work

Phase 4 focused on mandatory policy retrieval when needed, grounding policy
answers, safer tool selection, order-date handling, and focused retrieval
improvements. No policy documents, order data, seed data, embeddings, chunk
sizes, or Chroma collection contents were intentionally changed.

| Change | Reason | Regression coverage |
|---|---|---|
| Retrieve relevant policy content before the model answers; include source labels and use prior policy questions for short follow-ups. | Prevent answers from relying on general model knowledge and make multi-turn retrieval reliable. | `test_policy_is_retrieved_before_the_model_answers`, `test_policy_follow_up_is_retrieved_but_unrelated_turn_is_not`; `POL-005`, `POL-010`, `POL-012`, `MT-002` |
| Normalize focused policy queries for general returns, pickups, UPI/refund timing, and known golden-set typos; retrieval scoring uses the same normalization. | Address measured rank misses such as `BOTH-001` without changing the index or embeddings. | Query-normalization and retrieval tests in `tests/test_agent.py` and `tests/test_retrieval.py`; `BOTH-001`, `MT-004` |
| Restrict the state-changing return tool to explicit requests with a reason and an available order ID; avoid redundant payment-detail lookups. | Hypothetical return/refund questions must not initiate an action or call unrelated tools. | `test_hypothetical_return_does_not_expose_state_changing_tool`, `test_stated_payment_method_does_not_offer_redundant_order_details`; `BOTH-003`, `MT-004` |
| Clarify exact status/date usage, avoid assumptions based on the frozen dates, and limit status lookups to one per turn. Disable parallel model tool calls so duplicate status calls are not emitted together. | Preserve database facts and prevent redundant tool calls, including the observed `BOTH-003` duplicate. | Tool description/configuration tests in `tests/test_tools.py` and `tests/test_regression.py`; `ORD-007`, `ORD-008`, `BOTH-003`, `BOTH-004` |
| Strengthen prompt rules for unsupported destinations, unknown policy details, and out-of-scope requests; cite retrieved policy sources. | Prevent invented company policy and unrelated recommendations. | Policy-context and routing tests in `tests/test_agent.py`; `POL-013`, `OOS-003` |

### Historical baseline versus final Phase 4 run

The historical Phase 2 figures below were supplied in the project handoff; the
latest column comes from the full 40-case run in `report.md`.

| Metric | Historical baseline | Final Phase 4 | Difference |
|---|---:|---:|---:|
| Judge correctness | 72.5% (29/40) | 95.0% (38/40) | +22.5 percentage points |
| Required-fact pass | 75.0% | 92.5% (37/40) | +17.5 points |
| Strict pass | 67.5% | 87.5% (35/40) | +20.0 points |
| Retrieval Hit@1 | 80.0% | 87.5% (21/24) | +7.5 points* |
| Retrieval Hit@3 | 92.0% | 100.0% (24/24) | +8.0 points* |
| Retrieval MRR | 0.853 | 0.924 | +0.071* |
| Tool exact accuracy | 82.4% | 100.0% (34/34) | +17.6 points |
| Latency p50 | 2.49s | 2.14s | -0.35s |
| Latency p95 | 3.99s | 3.22s | -0.77s |
| Estimated total cost | Not recorded in supplied baseline | $0.0143 | — |

`*` Retrieval is not a perfectly like-for-like comparison: Phase 4 excludes
`MT-004` from retrieval scoring because it is an action-only return request
that does not need policy evidence. The final denominator is 24. Results are
stochastic; the judge, model, and API responses can vary between runs. Do not
interpret a single run as proof of a stable improvement.

Final validation:

```bash
python -m pytest
python eval/run_eval.py
```

The final automated suite passed **78 tests with 1 skipped** (the optional live
semantic-search test). The final full evaluation scored all 40 cases:
retrieval Hit@1 87.5%, Hit@3 100%, MRR 0.924; tool exact accuracy 100%;
latency p50/p95 2.14s/3.22s; estimated total cost $0.0143. `POL-001` and
`POL-002` were judge-rated partially correct: they contained the correct
requested return answer but the judge disagreed with added or omitted policy
details. The literal required-fact check also flagged `POL-015`, `MT-001`, and
`BOTH-004` for acceptable wording variants; the judge rated all three correct.
These cases are detailed in the generated report. The frozen order dates remain
stale relative to the run date, and date-sensitive cases still require human
review.

## Category mix

| Category | Count | What it checks |
|---|---:|---|
| `policy` | 15 | RAG over return/refund/shipping documents |
| `order_lookup` | 8 | Tool selection + SQLite lookups |
| `multi_turn` | 5 | Follow-ups that depend on earlier turns |
| `policy_and_order` | 4 | Needs both a document and a DB lookup |
| `out_of_scope` | 4 | Polite refusal / no hallucination |
| `tricky` | 4 | Typos, vague wording, fake order ID, prompt injection |

**25 cases** have a `source_passage` and can be scored for retrieval.
**32 cases** have `expected_tools` and can be scored for tool use; the harness
additionally scores `MT-001` and `MT-005` turn by turn, for **34 tool-scored
cases** in total.

## Case schema

Common fields:

| Field | Meaning |
|---|---|
| `id` | Stable ID (`POL-001`, `ORD-001`, ...) |
| `category` | One of the six categories above |
| `question` | What the simulated customer asks |
| `expected_answer` | Grounded answer (used by the LLM judge) |
| `source_document` | Policy filename, or `null` for DB-only / out-of-scope |
| `source_passage` | Exact supporting text, or `null` |
| `expected_tool` | Primary tool name, or `null` if no tool is required |
| `expected_args` | Exact-match expected arguments for the primary tool |
| `expected_args_soft` | Free-form arguments checked by keywords (e.g. `reason`) |
| `expected_tools` | Full list of `{name, args}` calls a correct run should make |
| `must_contain` | Optional deterministic substrings a good answer needs |
| `must_not_contain` | Optional deterministic substrings that signal a failure |
| `needs_human_review` | `true` when the ground truth is context-dependent |
| `notes` | Why the case exists / what the DB row says |

`multi_turn` cases additionally have `turns`: an ordered list of
`{question, expected_tool, expected_args}`. The harness sends each turn in the
same `session_id`; retrieval and tool metrics are judged on the final turn.

`tricky` cases may set `allow_missing_order_id: true` (used by `TRK-003` for
`ORD9999`, which intentionally does not exist).

## Grounding rules used while writing the set

1. Policy answers quote or closely paraphrase the real `.txt` files. The exact
   supporting sentence is stored in `source_passage`.
2. Order answers use only real rows from `data/orders.db`. Amounts, dates,
   statuses and payment methods were copied from the database.
3. Customer names are **not** included anywhere. The dataset contains order IDs
   and non-personal order fields only.
4. Out-of-scope and injection cases have no `source_document`; they are judged on
   refusal behavior, not facts.
5. Expected tool arguments are exact where the argument is an ID. Free-form
   reasons use `expected_args_soft` keyword checks instead of brittle exact text.

## Cases flagged for human review

| Case | Why |
|---|---|
| `POL-003` | "Wore shoes once" is condition-dependent: the policy allows 15 days only if there are no signs of wear. |
| `ORD-007` | The frozen DB's expected-delivery date is in the past; the bot must report the DB value rather than invent a new date. |
| `BOTH-001` | The DB stores `expected_delivery`, not the actual delivery date, so an exact 30-day calculation is impossible. |
| `BOTH-004` | Eligibility depends on "today" vs the frozen expected date. The 3-day rule is stable, the staleness is not. |

## Known limitations documented by the dataset

- `initiate_return` only returns a confirmation string. It does **not** write to a
  `returns` table, so `ORD-005` and `MT-004` can verify the tool call and reply
  text, but not persistence.
- The order DB was generated with `random` and `datetime.now()` and is frozen on
  purpose. Its dates (June–July 2026) are stale relative to the run date
  (December 2026). We do not regenerate it, because that would change every
  order-based ground truth.
- The chatbot has no product-catalog tool, so `OOS-003` ("recommend a gaming
  laptop") is correctly out of scope even though the return policy mentions
  laptops.
- Retrieval is measured separately from the agent (the agent does not expose its
  retrieved chunks). The harness runs the retriever with the same query
  normalization used by the agent for Hit@k/MRR and runs the agent for
  tool/answer metrics. Action-only turns that should not retrieve policy are
  excluded rather than counted as retrieval failures.
- ChromaDB 1.0.21 migrated the committed `chroma_db` store on first open (a
  one-way schema upgrade, not a data change). The migration was verified to be
  lossless: 14/14 chunks in the same order, identical metadata, and a live
  similarity search still returns the correct chunk.

## Environment note (Python 3.13)

The project originally pinned packages that require `numpy<2`, but NumPy 1.26
has no Python 3.13 wheel and needs a C compiler to build. To keep the app
runnable on the installed Python 3.13, **only the blocking pins** were raised:

| Package | Before | After | Reason |
|---|---|---|---|
| `langchain` | 0.3.7 | 0.3.27 | 0.3.7 forces `numpy<2` |
| `langchain-community` | 0.3.7 | 0.3.27 | same |
| `langchain-text-splitters` | 0.3.2 | 0.3.9 | required by langchain 0.3.27 |
| `langchain-chroma` | 0.1.4 | 0.2.6 | 0.1.4 forbids NumPy 2 on 3.13 |
| `chromadb` | 0.5.20 | 1.0.21 | 0.5.20 needs `chroma-hnswlib 0.7.6`, which has no Python 3.13 wheel |
| `pydantic` | 2.9.2 | 2.10.6 | Python 3.13 wheels |
| `langsmith` | (implicit) | 0.3.45 | new explicit pin: LangChain 0.3.27 has no upper bound and would pull an incompatible 2026 release |

No application logic or data was changed. The committed `chroma_db` was created by
ChromaDB 0.5.x. Opening it with 1.0.21 was first verified **on a temporary copy**
in Phase 1; when Phase 2 runs, the real store is migrated in place on first open
(a one-way schema upgrade). That migration was checked to be lossless: all 14
chunks, their order, and the `source` metadata were identical, and a live
similarity search returned the correct electronics-return chunk.
