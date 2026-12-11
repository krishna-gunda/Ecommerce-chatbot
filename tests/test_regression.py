"""
test_regression.py
------------------
Regression tests for behaviour the project depends on but that is easy to
break silently:

  * the order database schema and status values,
  * every real order still being reachable through the tools,
  * the agent being built with the documented models, collection and k=3,
  * key business rules still being present in the policy documents,
  * the Phase 1 golden set still validating against the data.

These are intentionally literal. If one fails, something that the app (or the
evaluation) relies on has changed and needs a deliberate decision.
"""

from __future__ import annotations

import sqlite3
import subprocess
import sys

import agent
from helpers import (
    ORDERS_DB,
    POLICY_DIR,
    ROOT,
    FakeVectorStore,
    ScriptedChatModel,
    fetch_all,
)
from tools import get_order_details, get_order_status


# ---------------------------------------------------------------------------
# The order database
# ---------------------------------------------------------------------------

EXPECTED_COLUMNS = [
    "order_id",
    "customer_name",
    "product_name",
    "order_date",
    "expected_delivery",
    "status",
    "current_location",
    "amount",
    "payment_method",
]

KNOWN_STATUSES = {"Placed", "Processing", "Shipped", "Out for Delivery", "Delivered"}


def _read_only_connection():
    """Open the real database in read-only mode so a test can never write it."""
    uri = f"file:{ORDERS_DB.as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def test_orders_table_schema_is_unchanged():
    connection = _read_only_connection()
    try:
        columns = [row[1] for row in connection.execute("PRAGMA table_info(orders)")]
    finally:
        connection.close()

    assert columns == EXPECTED_COLUMNS


def test_order_ids_and_statuses_are_the_expected_shape(orders_db_copy):
    ids = [row[0] for row in fetch_all(orders_db_copy, "SELECT order_id FROM orders")]
    statuses = {
        row[0] for row in fetch_all(orders_db_copy, "SELECT DISTINCT status FROM orders")
    }

    assert len(ids) == 30
    assert ids == [f"ORD{number}" for number in range(1001, 1031)]
    assert statuses <= KNOWN_STATUSES
    assert statuses == KNOWN_STATUSES


def test_every_real_order_is_retrievable_by_both_tools(orders_db_copy):
    """
    The app promises an answer for any order in the DB. Iterating over the real
    IDs (on a temporary copy) catches a renamed column or a changed ID format.
    """
    ids = [row[0] for row in fetch_all(orders_db_copy, "SELECT order_id FROM orders")]

    for order_id in ids:
        status = get_order_status.invoke({"order_id": order_id})
        details = get_order_details.invoke({"order_id": order_id})

        assert "couldn't find any order" not in status, order_id
        assert "couldn't find any order" not in details, order_id
        assert f"Order {order_id}" in status


# ---------------------------------------------------------------------------
# Agent configuration
# ---------------------------------------------------------------------------


def test_build_agent_uses_the_documented_models_and_retriever(monkeypatch):
    """
    Pin the settings that the evaluation and README describe. A silent model or
    collection change would make old evaluation results meaningless.
    """
    captured: dict = {}
    store = FakeVectorStore([])

    def fake_chat_model(*args, **kwargs):  # noqa: ANN001
        captured["chat"] = kwargs
        return ScriptedChatModel(responses=["ok"])

    def fake_embeddings(*args, **kwargs):  # noqa: ANN001
        captured["embeddings"] = kwargs
        return object()

    def fake_chroma(*args, **kwargs):  # noqa: ANN001
        captured["chroma"] = kwargs
        return store

    monkeypatch.setattr(agent, "ChatOpenAI", fake_chat_model)
    monkeypatch.setattr(agent, "OpenAIEmbeddings", fake_embeddings)
    monkeypatch.setattr(agent, "Chroma", fake_chroma)

    agent.build_agent()

    assert captured["chat"] == {
        "model": "gpt-4o-mini",
        "temperature": 0,
        "model_kwargs": {"parallel_tool_calls": False},
    }
    assert captured["embeddings"] == {"model": "text-embedding-3-small"}
    assert captured["chroma"]["persist_directory"] == "./chroma_db"
    assert captured["chroma"]["collection_name"] == "ecommerce_policies"
    assert store.search_kwargs == {"k": 3}


# ---------------------------------------------------------------------------
# Policy content
# ---------------------------------------------------------------------------


def test_policy_documents_still_contain_the_key_business_rules():
    """The rules the golden set and the README quote must not drift."""
    corpus = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted(POLICY_DIR.glob("*.txt"))
    )

    for rule in [
        "returned within 30 days of delivery",
        "shorter return window of 10 days",
        "returned within 15 days",
        "pickup is scheduled within 2 to 4 business days",
        "refunds are processed within 5 to 7 business days",
        "credited to the same bank account",
        "ship only within India",
        "5 to 7 business days",
        "5 percent bonus",
    ]:
        assert rule in corpus, f"policy rule missing: {rule!r}"


# ---------------------------------------------------------------------------
# The golden set (Phase 1) is still grounded
# ---------------------------------------------------------------------------


def test_golden_set_validator_still_passes():
    """
    Runs the Phase 1 validator as its own process. It re-checks that every
    expected fact is grounded in the policy files and that every order ID
    exists, so a policy/DB edit that invalidates the dataset is caught here too.
    """
    result = subprocess.run(
        [sys.executable, "eval/validate_golden_set.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
