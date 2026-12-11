"""
pricing.py
----------
Token prices used to estimate evaluation cost.

Prices are OpenAI list prices in US dollars per 1,000,000 tokens. They were
correct when this file was written (2026-12) and are intentionally kept in one
place so they are easy to update. The report prints these assumptions next to
the cost so the numbers are never presented as exact billing.

Note: cached input tokens and batch discounts are NOT modelled. This is a
planning estimate, not an invoice.
"""

# gpt-4o-mini (used by both the chatbot and the judge)
GPT4O_MINI_INPUT_PER_1M = 0.15
GPT4O_MINI_OUTPUT_PER_1M = 0.60

# text-embedding-3-small (used to embed retrieval queries)
EMBEDDING_3_SMALL_PER_1M = 0.02


def llm_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Estimated USD cost of gpt-4o-mini usage."""
    return (
        (input_tokens or 0) / 1_000_000 * GPT4O_MINI_INPUT_PER_1M
        + (output_tokens or 0) / 1_000_000 * GPT4O_MINI_OUTPUT_PER_1M
    )


def embedding_cost_usd(tokens: int) -> float:
    """Estimated USD cost of text-embedding-3-small usage."""
    return (tokens or 0) / 1_000_000 * EMBEDDING_3_SMALL_PER_1M
