"""
test_tools.py
-------------
Unit tests for the three action tools in `tools.py`.

The tools are the only place where the chatbot touches the order database, so
these tests focus on:

  * the exact reply text (it is shown to customers verbatim),
  * the "not found" and "not delivered" branches,
  * money / date formatting,
  * the documented limitation that `initiate_return` does NOT write anything,
  * SQL safety (order IDs are passed as query parameters, not string-built SQL).

Every test runs against `orders_db_copy`, a temporary copy of the real
database, and never against `data/orders.db` itself.
"""

from __future__ import annotations

import sqlite3

from helpers import fetch_all
from tools import custom_tools, get_order_details, get_order_status, initiate_return


# ---------------------------------------------------------------------------
# Wiring / contract
# ---------------------------------------------------------------------------


def test_all_three_tools_are_exported():
    """agent.py imports `custom_tools`; the agent must see exactly these three."""
    assert [tool.name for tool in custom_tools] == [
        "get_order_status",
        "get_order_details",
        "initiate_return",
    ]


def test_tool_schemas_describe_their_inputs():
    """
    Tool descriptions guide selection, and a missing argument would silently
    make the agent worse, so pin the documented basics.
    """
    assert "status" in get_order_status.description.lower()
    assert "only if the customer asks where it is" in get_order_status.description.lower()
    status_description = " ".join(get_order_status.description.lower().split())
    assert "at most once per customer turn" in status_description
    assert "order_id" in get_order_status.args
    assert "order_id" in get_order_details.args
    assert "already provided" in get_order_details.description.lower()

    # reason is free text but still required for a return.
    assert set(initiate_return.args) == {"order_id", "reason"}
    return_description = " ".join(initiate_return.description.lower().split())
    assert "explicitly asks" in return_description
    assert "not authorization to use this tool" in return_description


# ---------------------------------------------------------------------------
# get_order_status
# ---------------------------------------------------------------------------


def test_get_order_status_returns_known_order(orders_db_copy):
    """Exact wording matters: the agent quotes this string back to the customer."""
    result = get_order_status.invoke({"order_id": "ORD1004"})

    assert result == (
        "Order ORD1004 is currently 'Shipped'. "
        "It is at Chennai Sorting Center, and the expected delivery date is 2026-07-07."
    )


def test_get_order_status_unknown_order_is_polite(orders_db_copy):
    result = get_order_status.invoke({"order_id": "ORD9999"})

    assert result == (
        "I couldn't find any order with ID ORD9999. Please double-check the order ID."
    )


def test_get_order_status_is_case_sensitive_like_the_ids(orders_db_copy):
    """IDs are stored uppercase; a lowercase ID is a miss, not a crash."""
    result = get_order_status.invoke({"order_id": "ord1004"})

    assert "couldn't find any order" in result


def test_get_order_status_does_not_write_anything(orders_db_copy):
    before = orders_db_copy.read_bytes()

    get_order_status.invoke({"order_id": "ORD1004"})

    assert orders_db_copy.read_bytes() == before


# ---------------------------------------------------------------------------
# get_order_details
# ---------------------------------------------------------------------------


def test_get_order_details_formats_amount_with_two_decimals(orders_db_copy):
    """
    ORD1016 is stored as 4241.9 (a float). Customers must see 4241.90, not
    4241.9, so the tool uses an explicit `:.2f` format.
    """
    result = get_order_details.invoke({"order_id": "ORD1016"})

    assert result == (
        "Order ORD1016: Mechanical Keyboard, ordered on 2026-07-09 "
        "for Rs. 4241.90, paid via UPI."
    )


def test_get_order_details_returns_payment_method(orders_db_copy):
    """Payment method is needed for refund questions (e.g. UPI vs cash)."""
    result = get_order_details.invoke({"order_id": "ORD1022"})

    assert "Water Bottle" in result
    assert "Rs. 4288.69" in result
    assert "paid via UPI" in result


def test_get_order_details_unknown_order(orders_db_copy):
    result = get_order_details.invoke({"order_id": "ORD9999"})

    assert result == "I couldn't find any order with ID ORD9999."


# ---------------------------------------------------------------------------
# initiate_return
# ---------------------------------------------------------------------------


def test_initiate_return_succeeds_for_delivered_order(orders_db_copy):
    result = initiate_return.invoke(
        {"order_id": "ORD1022", "reason": "arrived damaged"}
    )

    assert "Return initiated for order ORD1022" in result
    assert "arrived damaged" in result
    assert "2-4 business days" in result


def test_initiate_return_refuses_a_shipped_order(orders_db_copy):
    """Returns are only possible after delivery; ORD1004 is still Shipped."""
    result = initiate_return.invoke(
        {"order_id": "ORD1004", "reason": "changed my mind"}
    )

    assert "cannot be returned right now" in result
    assert "'Shipped'" in result
    assert "Returns are only possible after delivery." in result


def test_initiate_return_unknown_order(orders_db_copy):
    result = initiate_return.invoke({"order_id": "ORD9999", "reason": "test"})

    assert result == "I couldn't find any order with ID ORD9999."


def test_initiate_return_does_not_persist_anything(orders_db_copy):
    """
    Known limitation, documented in the README: the tool only returns a
    confirmation string. It must not change the order status, and it must not
    create a returns table. This test makes the limitation explicit so that
    adding persistence later is a conscious, visible change.
    """
    before_rows = fetch_all(orders_db_copy, "SELECT * FROM orders ORDER BY order_id")
    before_tables = {
        row[0]
        for row in fetch_all(
            orders_db_copy, "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }

    initiate_return.invoke({"order_id": "ORD1022", "reason": "too small"})

    after_rows = fetch_all(orders_db_copy, "SELECT * FROM orders ORDER BY order_id")
    after_tables = {
        row[0]
        for row in fetch_all(
            orders_db_copy, "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }

    assert after_rows == before_rows
    assert after_tables == before_tables
    assert "returns" not in after_tables


# ---------------------------------------------------------------------------
# SQL safety
# ---------------------------------------------------------------------------


def test_order_id_is_parameterised_not_string_built(orders_db_copy):
    """
    A hostile ID must behave like any other unknown ID. If the query were
    built with an f-string, `' OR '1'='1` would return the first order instead
    of the not-found message.
    """
    hostile_id = "ORD1001' OR '1'='1"

    assert "couldn't find any order" in get_order_status.invoke({"order_id": hostile_id})
    assert "couldn't find any order" in get_order_details.invoke({"order_id": hostile_id})
    assert "couldn't find any order" in initiate_return.invoke(
        {"order_id": hostile_id, "reason": "x"}
    )

    # And the table is still intact.
    assert len(fetch_all(orders_db_copy, "SELECT * FROM orders")) == 30


def test_tools_open_and_close_their_own_connection(orders_db_copy):
    """
    A leaked SQLite connection can lock the database on Windows. Calling a tool
    twice must not raise "database is locked".
    """
    for _ in range(3):
        get_order_status.invoke({"order_id": "ORD1005"})

    # If a connection were still open with a write lock, this would fail.
    connection = sqlite3.connect(orders_db_copy)
    try:
        connection.execute("SELECT COUNT(*) FROM orders").fetchone()
    finally:
        connection.close()
