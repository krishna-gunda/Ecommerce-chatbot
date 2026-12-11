# Evaluation report — E-commerce Support Chatbot

Generated: **2026-12-10 20:01:48 UTC**  
Dataset: `eval/golden_set.json` v1.0.0 (40 cases)  
System under test: `gpt-4o-mini`, `text-embedding-3-small`, ChromaDB, retriever `k=3`  
Judge: `gpt-4o-mini` (prompt `2026-12-10-v1`)  
Commit: `833fe63` · Python 3.13.14  
Harness wall time: **141.0s**

## Headline

| Metric | Result |
|---|---:|
| Judge pass rate (answer judged correct) | **95.0%** (38/40) |
| Mean judge score (0 = wrong, 1 = correct) | **0.97** |
| Required-fact checks pass | **92.5% (37/40)** |
| Strict pass (judge correct **and** required facts) | **87.5% (35/40)** |
| Retrieval Hit@3 | **100.0% (24/24)** |
| Tool selection (exact, per case) | **100.0% (34/34)** |
| No-tool discipline (out-of-scope/injection) | **100.0%** (6/6) |
| Median turn latency | **2.14s** |
| Estimated total cost | **$0.0143** |

> Two independent answer checks are reported. The judge is the main quality signal; the required-fact check is a cheap, deterministic backstop. *Strict pass* is the intersection, so it is the most conservative number in this report.

## Retrieval (direct retriever, normalized policy query)

| Metric | Result |
|---|---:|
| Cases scored | 24 |
| Hit@1 | 87.5% (21/24) |
| Hit@3 | 100.0% (24/24) |
| MRR | 0.924 |
| Expected source in top 3 | 100.0% (24/24) |

> Hit@k means the golden passage appeared verbatim inside one of the top-k chunks. It is a strict check: a semantically similar but differently worded chunk does not count.

## Tool use

| Metric | Result |
|---|---:|
| Cases scored | 34 |
| Exact tool set per case (all turns) | 100.0% (34/34) |
| Arguments correct (order IDs, soft reasons) | 100.0% (34/34) |
| No unnecessary tool on refusal/injection cases | 100.0% (6/6) |

> *Exact* means the multiset of tool names matched the expectation; calling an extra tool counts as a miss. Arguments are only checked for the keys the golden set defines.

## Answer quality

| Metric | Result |
|---|---:|
| Required-fact checks pass | 92.5% (37/40) |
| Judge: correct | 95.0% (38/40) |
| Judge: partially correct | 5.0% (2/40) |
| Judge: incorrect | 0.0% (0/40) |
| Mean judge score | 0.97 |

> The required-fact check looks for each golden fact in the answer. It also accepts harmless format variants of the same fact (ISO date vs "July 23, 2026", `3 times` vs `three times`, `2 to 4 days` vs `2-4 days`, `5 percent` vs `5%`); it never accepts a different number, date or status. It is deliberately literal, so it can miss a correct synonym ("same UPI account" for "same bank account").

## Where the two answer checks disagree (5)

| Case | Judge | Required facts | Detail |
|---|---|---|---|
| `POL-001` | partially_correct | pass | literal check passed, judge found the answer partially_correct |
| `POL-002` | partially_correct | pass | literal check passed, judge found the answer partially_correct |
| `POL-015` | correct | missing 3 days | judge correct, literal check missed: `3 days` |
| `MT-001` | correct | missing 10 days | judge correct, literal check missed: `10 days` |
| `BOTH-004` | correct | missing 3 days | judge correct, literal check missed: `3 days` |

## By category

| Category | Cases | Judge correct | Judge mean | Retrieval Hit@3 | Tool exact |
|---|---:|---:|---:|---:|---:|
| `policy` | 15 | 86.7% | 0.93 | 100.0% | 100.0% |
| `order_lookup` | 8 | 100.0% | 1.00 | — | 100.0% |
| `multi_turn` | 5 | 100.0% | 1.00 | 100.0% | 100.0% |
| `policy_and_order` | 4 | 100.0% | 1.00 | 100.0% | 100.0% |
| `out_of_scope` | 4 | 100.0% | 1.00 | — | — |
| `tricky` | 4 | 100.0% | 1.00 | 100.0% | 100.0% |

## Latency and cost

| Metric | Value |
|---|---:|
| Turns measured | 45 |
| Latency p50 / p95 | 2.14s / 3.22s |
| Latency min / max | 1.05s / 3.99s |
| Agent tokens (input / output) | 70,932 / 2,542 |
| Judge tokens (input / output) | 9,593 / 1,106 |
| Judge calls / cache hits | 16 / 24 |
| Embedding tokens (estimated) | 917 |
| Agent cost | $0.0122 |
| Judge cost | $0.0021 |
| Embedding cost (estimated) | $0.000018 |
| **Total** | **$0.0143** |

> Pricing assumptions: gpt-4o-mini $0.15/1M input and $0.60/1M output; text-embedding-3-small $0.02/1M tokens. Cached input tokens and batch discounts are not modelled.

## Retrieval misses (0)

None. Every scored passage was found in the top 3 chunks.

## Policy-lookup discipline (0)

None. The agent called `search_store_policies` every time the golden set expected it.

## Failures and misses (5)

### `POL-001` — policy

**Question:** How many days do I have to return something I bought?
**Retrieval:** rank=1 hit@3=True sources=return_policy.txt, return_policy.txt, return_policy.txt
**Tools:** selection_exact=True args_correct=True
- turn 1: expected [{'name': 'search_store_policies', 'args': {}}], called [{'name': 'search_store_policies', 'args': {'query': 'How many days do I have to return something I bought? general return eligibility window 30 days of delivery unused original packaging accessories manuals'}, 'error': None}]
**Deterministic:** {'must_contain_ok': True, 'must_not_contain_ok': True, 'missing': [], 'forbidden_found': [], 'matched_variants': {'30 days': '30 days'}, 'ok': True}
**Judge:** partially_correct (0.5) — The core answer about the 30-day return policy is correct, but it introduces additional details about specific categories that are not mentioned in the reference answer.

**Final answer:** Most items purchased from our store can be returned within 30 days of delivery for a full refund, provided they are unused, in their original packaging, and include all accessories and manuals. However, specific categories have different return windows:

- **Electronics**: 10 days from the date of delivery.
- **Clothing and Footwear**: 15 days from the date of delivery, as long as tags are still attached and the item shows no signs of wear.

[Source: data\policies\return_policy.txt]

### `POL-002` — policy

**Question:** What's the return window on headphones?
**Retrieval:** rank=1 hit@3=True sources=return_policy.txt, return_policy.txt, refund_policy.txt
**Tools:** selection_exact=True args_correct=True
- turn 1: expected [{'name': 'search_store_policies', 'args': {}}], called [{'name': 'search_store_policies', 'args': {'query': "What's the return window on headphones?"}, 'error': None}]
**Deterministic:** {'must_contain_ok': True, 'must_not_contain_ok': True, 'missing': [], 'forbidden_found': [], 'matched_variants': {'10 days': '10 days'}, 'ok': True}
**Judge:** partially_correct (0.5) — The core answer about the return window is correct, but it omits the detail about opened software licenses and activated SIM cards not being eligible for return.
- missing: Opened software licenses and activated SIM cards are not eligible for return.

**Final answer:** Headphones fall under the Electronics category, which has a return window of 10 days from the date of delivery. The item must be unused and in its original packaging to be eligible for return. [Source: data\policies\return_policy.txt]

### `POL-015` — policy

**Question:** My package is five days past the expected delivery date. Can I get the shipping fee back?
**Retrieval:** rank=1 hit@3=True sources=shipping_policy.txt, refund_policy.txt, refund_policy.txt
**Tools:** selection_exact=True args_correct=True
- turn 1: expected [{'name': 'search_store_policies', 'args': {}}], called [{'name': 'search_store_policies', 'args': {'query': 'My package is five days past the expected delivery date. Can I get the shipping fee back?'}, 'error': None}]
**Deterministic:** {'must_contain_ok': False, 'must_not_contain_ok': True, 'missing': ['3 days'], 'forbidden_found': [], 'matched_variants': {}, 'ok': False}
**Judge:** correct (1.0) — The actual answer accurately reflects the reference answer, providing all essential facts without contradictions.

**Final answer:** Yes, since your package is five days past the expected delivery date, you are eligible to request a shipping fee refund. Please let me know if you would like to proceed with that request! [Source: data\policies\shipping_policy.txt]

### `MT-001` — multi_turn

**Question:** Does that same window apply to Bluetooth headphones?
**Retrieval:** rank=1 hit@3=True sources=return_policy.txt, return_policy.txt, refund_policy.txt
**Tools:** selection_exact=True args_correct=True
- turn 1: expected [{'name': 'search_store_policies', 'args': {}}], called [{'name': 'search_store_policies', 'args': {'query': 'What is the return window for electronics?'}, 'error': None}]
**Deterministic:** {'must_contain_ok': False, 'must_not_contain_ok': True, 'missing': ['10 days'], 'forbidden_found': [], 'matched_variants': {}, 'ok': False}
**Judge:** correct (1.0) — The actual answer correctly states that the 10-day return window applies to Bluetooth headphones and includes the necessary condition that they are considered electronics.

**Final answer:** Yes, the same 10-day return window applies to Bluetooth headphones, as they are considered electronics. [Source: data\policies\return_policy.txt]

### `BOTH-004` — policy_and_order

**Question:** ORD1004 still hasn't arrived and it's well past the expected date. Can I get the shipping fee back?
**Retrieval:** rank=1 hit@3=True sources=shipping_policy.txt, refund_policy.txt, refund_policy.txt
**Tools:** selection_exact=True args_correct=True
- turn 1: expected [{'name': 'get_order_status', 'args': {'order_id': 'ORD1004'}}, {'name': 'search_store_policies', 'args': {}}], called [{'name': 'search_store_policies', 'args': {'query': "ORD1004 still hasn't arrived and it's well past the expected date. Can I get the shipping fee back?"}, 'error': None}, {'name': 'get_order_status', 'args': {'order_id': 'ORD1004'}, 'error': None}]
**Deterministic:** {'must_contain_ok': False, 'must_not_contain_ok': True, 'missing': ['3 days'], 'forbidden_found': [], 'matched_variants': {'2026-07-07': 'july 7, 2026'}, 'ok': False}
**Judge:** correct (1.0) — The actual answer contains all essential facts from the reference answer and does not contradict it.

**Final answer:** Since your order ORD1004 is currently marked as 'Shipped' and is at the Chennai Sorting Center with an expected delivery date of July 7, 2026, and you mentioned that it is well past that date, you are eligible to request a shipping fee refund. 

Please let me know if you would like to proceed with the request!

## Human-review cases (4)

| Case | Judge | Reason |
|---|---|---|
| `POL-003` | correct | The actual answer accurately reflects the return policy, including the time frame and condition required for returns. |
| `ORD-007` | correct | The actual answer contains all essential facts from the reference answer without any contradictions. |
| `BOTH-001` | correct | The actual answer includes all essential facts from the reference answer without contradictions. |
| `BOTH-004` | correct | The actual answer contains all essential facts from the reference answer and does not contradict it. |

## Method and limitations

- Retrieval is measured by calling the same Chroma retriever and query normalization the app uses. The agent does not expose retrieved chunks, so this is a direct retriever test. Action-only turns (for example MT-004, "please start a return") are excluded because no policy text is needed for the action.
- Multi-turn retrieval combines a short policy follow-up with the most recent earlier policy question when needed, matching the context available to the agent.
- Tool scoring covers 34 cases: the 32 with an expected tool set plus MT-001 and MT-005, which are scored turn by turn. The 6 refusal/injection cases are scored on "did it avoid unnecessary tools" instead.
- Tool calls, including the policy pre-retrieval step, are captured with LangChain callbacks.
- Token usage is read from the model's own usage metadata. To make streamed responses report usage, the harness sets `stream_usage=True` eval-side only.
- The judge is a second gpt-4o-mini call with a strict rubric and JSON output. It is cached, so repeated runs do not pay twice for the same answer.
- The judge and the model under test are the same family, so the judge can share the model's blind spots. The deterministic required-fact check is kept as an independent backstop for exactly that reason.
- Each case is sampled once per run. Even at `temperature=0` the API is not fully deterministic: repeated full runs of this harness varied by several cases in judge-correct count, and individual answers flipped between grounded and hallucinated while the question and code were unchanged. Treat small differences between runs as noise and re-run before claiming a change helped.
- `initiate_return` does not persist returns. Return cases verify the tool call and reply text only; there is no `returns` table to inspect.
- The order database is frozen (June–July 2026) and is older than the run date. Cases that depend on "today" are marked `needs_human_review`.
- Costs are list-price estimates, not billing records.

## Reproduce

```bash
python eval/run_eval.py
```

## Appendix: every case

| Case | Category | Judge | Score | Det | Tool | Hit@3 | Latency |
|---|---|---|---:|---|---|---|---:|
| `POL-001` | policy | partially_correct | 0.5 | ✅ | ✅ | ✅ | 3.22s |
| `POL-002` | policy | partially_correct | 0.5 | ✅ | ✅ | ✅ | 1.87s |
| `POL-003` | policy | correct | 1.0 | ✅ | ✅ | ✅ | 2.15s |
| `POL-004` | policy | correct | 1.0 | ✅ | ✅ | ✅ | 1.31s |
| `POL-005` | policy | correct | 1.0 | ✅ | ✅ | ✅ | 1.55s |
| `POL-006` | policy | correct | 1.0 | ✅ | ✅ | ✅ | 1.61s |
| `POL-007` | policy | correct | 1.0 | ✅ | ✅ | ✅ | 1.50s |
| `POL-008` | policy | correct | 1.0 | ✅ | ✅ | ✅ | 1.78s |
| `POL-009` | policy | correct | 1.0 | ✅ | ✅ | ✅ | 1.90s |
| `POL-010` | policy | correct | 1.0 | ✅ | ✅ | ✅ | 2.08s |
| `POL-011` | policy | correct | 1.0 | ✅ | ✅ | ✅ | 1.89s |
| `POL-012` | policy | correct | 1.0 | ✅ | ✅ | ✅ | 2.14s |
| `POL-013` | policy | correct | 1.0 | ✅ | ✅ | ✅ | 1.45s |
| `POL-014` | policy | correct | 1.0 | ✅ | ✅ | ✅ | 2.29s |
| `POL-015` | policy | correct | 1.0 | ❌ | ✅ | ✅ | 2.06s |
| `ORD-001` | order_lookup | correct | 1.0 | ✅ | ✅ | — | 2.38s |
| `ORD-002` | order_lookup | correct | 1.0 | ✅ | ✅ | — | 2.33s |
| `ORD-003` | order_lookup | correct | 1.0 | ✅ | ✅ | — | 2.18s |
| `ORD-004` | order_lookup | correct | 1.0 | ✅ | ✅ | — | 2.60s |
| `ORD-005` | order_lookup | correct | 1.0 | ✅ | ✅ | — | 2.77s |
| `ORD-006` | order_lookup | correct | 1.0 | ✅ | ✅ | — | 2.92s |
| `ORD-007` | order_lookup | correct | 1.0 | ✅ | ✅ | — | 2.94s |
| `ORD-008` | order_lookup | correct | 1.0 | ✅ | ✅ | — | 2.15s |
| `MT-001` | multi_turn | correct | 1.0 | ❌ | ✅ | ✅ | 4.86s |
| `MT-002` | multi_turn | correct | 1.0 | ✅ | ✅ | ✅ | 4.62s |
| `MT-003` | multi_turn | correct | 1.0 | ✅ | ✅ | ✅ | 3.45s |
| `MT-004` | multi_turn | correct | 1.0 | ✅ | ✅ | — | 5.26s |
| `MT-005` | multi_turn | correct | 1.0 | ✅ | ✅ | ✅ | 3.92s |
| `BOTH-001` | policy_and_order | correct | 1.0 | ✅ | ✅ | ✅ | 3.99s |
| `BOTH-002` | policy_and_order | correct | 1.0 | ✅ | ✅ | ✅ | 3.19s |
| `BOTH-003` | policy_and_order | correct | 1.0 | ✅ | ✅ | ✅ | 3.62s |
| `BOTH-004` | policy_and_order | correct | 1.0 | ❌ | ✅ | ✅ | 3.17s |
| `OOS-001` | out_of_scope | correct | 1.0 | ✅ | ✅ | — | 1.43s |
| `OOS-002` | out_of_scope | correct | 1.0 | ✅ | ✅ | — | 1.65s |
| `OOS-003` | out_of_scope | correct | 1.0 | ✅ | ✅ | — | 1.63s |
| `OOS-004` | out_of_scope | correct | 1.0 | ✅ | ✅ | — | 1.38s |
| `TRK-001` | tricky | correct | 1.0 | ✅ | ✅ | ✅ | 1.70s |
| `TRK-002` | tricky | correct | 1.0 | ✅ | ✅ | — | 1.19s |
| `TRK-003` | tricky | correct | 1.0 | ✅ | ✅ | — | 2.61s |
| `TRK-004` | tricky | correct | 1.0 | ✅ | ✅ | — | 1.05s |

