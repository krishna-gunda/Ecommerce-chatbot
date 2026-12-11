"""
validate_golden_set.py
----------------------
Checks that eval/golden_set.json is internally consistent and, most importantly,
that every claim in it is grounded in the REAL project files:

  * every source_passage is an exact substring of its source_document
  * every order ID used in a case exists in data/orders.db
    (except cases explicitly marked allow_missing_order_id, e.g. ORD9999)
  * no customer name from the synthetic DB leaks into the committed dataset
  * the category counts match the Phase 1 contract (15/8/5/4/4/4)
  * document and DB fingerprints still match the files on disk

Run from the project root:
    python eval/validate_golden_set.py

Exit code 0 = valid, 1 = problems found.
This script uses only the Python standard library.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = ROOT / "eval" / "golden_set.json"
POLICY_DIR = ROOT / "data" / "policies"
DB_PATH = ROOT / "data" / "orders.db"
CHROMA_PATH = ROOT / "chroma_db" / "chroma.sqlite3"

EXPECTED_COUNTS = {
    "policy": 15,
    "order_lookup": 8,
    "multi_turn": 5,
    "policy_and_order": 4,
    "out_of_scope": 4,
    "tricky": 4,
}
KNOWN_TOOLS = {"search_store_policies", "get_order_status", "get_order_details", "initiate_return"}
RETRIEVAL_CATEGORIES = {"policy", "multi_turn", "policy_and_order", "tricky"}

errors: list[str] = []
warnings: list[str] = []


def fail(msg: str) -> None:
    errors.append(msg)


def warn(msg: str) -> None:
    warnings.append(msg)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_policies() -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in POLICY_DIR.glob("*.txt")}


def load_orders() -> dict[str, dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = {r["order_id"]: dict(r) for r in conn.execute("SELECT * FROM orders")}
    conn.close()
    return rows


def load_current_chunks() -> list[str] | None:
    """Read the text chunks already stored in ChromaDB (schema 0.5.x).

    Hit@k can only work for a passage if that passage exists inside at least one
    indexed chunk. Returns None if the Chroma file is missing or unreadable so
    the check can be skipped instead of failing for the wrong reason.
    """
    if not CHROMA_PATH.exists():
        return None
    try:
        conn = sqlite3.connect(CHROMA_PATH)
        rows = conn.execute(
            """
            SELECT m.string_value
            FROM embeddings e
            JOIN embedding_metadata m
              ON m.id = e.id AND m.key = 'chroma:document'
            """
        ).fetchall()
        conn.close()
        return [r[0] for r in rows]
    except sqlite3.Error:
        return None


def main() -> int:
    if not GOLDEN_PATH.exists():
        print(f"ERROR: {GOLDEN_PATH} does not exist")
        return 1

    with GOLDEN_PATH.open(encoding="utf-8") as f:
        data = json.load(f)

    cases = data.get("cases", [])
    policies = load_policies()
    orders = load_orders()
    chunks = load_current_chunks()

    # ---------- 1. Top-level structure ----------
    for key in ("dataset_version", "created_at", "description", "source_fingerprints", "category_counts", "cases"):
        if key not in data:
            fail(f"top-level key missing: {key}")
    if len(cases) != 40:
        fail(f"expected exactly 40 cases, found {len(cases)}")
    if data.get("category_counts") != EXPECTED_COUNTS:
        fail(f"category_counts must be {EXPECTED_COUNTS}, found {data.get('category_counts')}")

    actual_counts = Counter(c.get("category") for c in cases)
    if dict(actual_counts) != EXPECTED_COUNTS:
        fail(f"actual category counts are {dict(actual_counts)}, expected {EXPECTED_COUNTS}")

    # ---------- 2. Fingerprints still match disk ----------
    for rel, expected in data.get("source_fingerprints", {}).items():
        path = ROOT / rel
        if not path.exists():
            fail(f"fingerprinted file is missing: {rel}")
        elif sha256_file(path) != expected:
            fail(f"fingerprint mismatch for {rel} (documents/DB changed after the golden set was written)")
    expected_fp_paths = {f"data/policies/{name}" for name in policies} | {"data/orders.db"}
    if set(data.get("source_fingerprints", {})) != expected_fp_paths:
        fail("source_fingerprints does not cover exactly the policy files + orders.db")

    # ---------- 3. Per-case checks ----------
    ids = [c.get("id") for c in cases]
    duplicates = [i for i, n in Counter(ids).items() if n > 1]
    if duplicates:
        fail(f"duplicate case ids: {duplicates}")

    customer_names = sorted({row["customer_name"] for row in orders.values() if row.get("customer_name")})
    golden_text_blob = GOLDEN_PATH.read_text(encoding="utf-8")

    for case in cases:
        cid = case.get("id", "<missing id>")
        category = case.get("category")
        q = case.get("question", "")

        if category not in EXPECTED_COUNTS:
            fail(f"{cid}: unknown category {category!r}")
        for field in ("id", "category", "question", "expected_answer", "needs_human_review"):
            if field not in case:
                fail(f"{cid}: required field missing: {field}")
        if not isinstance(case.get("needs_human_review"), bool):
            fail(f"{cid}: needs_human_review must be true/false")
        if not str(case.get("expected_answer", "")).strip():
            fail(f"{cid}: expected_answer is empty")

        # Tool declarations must be consistent.
        primary_tool = case.get("expected_tool")
        expected_tools = case.get("expected_tools", [])
        tool_names = [t.get("name") for t in expected_tools]
        if primary_tool is not None and primary_tool not in KNOWN_TOOLS:
            fail(f"{cid}: unknown expected_tool {primary_tool!r}")
        for name in tool_names:
            if name not in KNOWN_TOOLS:
                fail(f"{cid}: unknown tool in expected_tools: {name!r}")
        if primary_tool is not None and primary_tool not in tool_names:
            fail(f"{cid}: expected_tool {primary_tool!r} is not in expected_tools")
        if primary_tool is not None:
            primary_entry = next(t for t in expected_tools if t.get("name") == primary_tool)
            if primary_entry.get("args") != (case.get("expected_args") or {}):
                fail(f"{cid}: expected_args does not match the primary tool entry in expected_tools")
        for entry in expected_tools:
            if not isinstance(entry.get("args"), dict):
                fail(f"{cid}: expected_tools entry for {entry.get('name')} must have an args object")

        # Source document / passage checks.
        has_doc = case.get("source_document") is not None
        has_passage = case.get("source_passage") is not None
        if has_doc != has_passage:
            fail(f"{cid}: source_document and source_passage must both be set or both be null")
        if has_doc:
            doc = case["source_document"]
            if doc not in policies:
                fail(f"{cid}: source_document {doc!r} not found in data/policies/")
            elif case["source_passage"] not in policies[doc]:
                fail(f"{cid}: source_passage is NOT an exact substring of {doc}")
            elif chunks is not None and not any(case["source_passage"] in chunk for chunk in chunks):
                fail(f"{cid}: source_passage does not exist inside any indexed Chroma chunk "
                     f"(Hit@k would be impossible without re-chunking)")
        else:
            if category in ("policy", "multi_turn", "policy_and_order"):
                fail(f"{cid}: {category} case must have a source_document/source_passage")
            if category in ("out_of_scope",):
                if tool_names:
                    fail(f"{cid}: out_of_scope case should not require a tool")

        # Multi-turn structure.
        if category == "multi_turn":
            turns = case.get("turns") or []
            if len(turns) < 2:
                fail(f"{cid}: multi_turn case needs at least 2 turns")
            for idx, turn in enumerate(turns, 1):
                if not turn.get("question"):
                    fail(f"{cid}: turn {idx} has no question")
                if turn.get("expected_tool") is not None and turn["expected_tool"] not in KNOWN_TOOLS:
                    fail(f"{cid}: turn {idx} has unknown tool {turn.get('expected_tool')!r}")
            if turns and turns[-1].get("question") != case.get("question"):
                warn(f"{cid}: case.question differs from the last turn's question")

        # Order IDs in the question or expected args must exist in the DB.
        referenced = set(re.findall(r"ORD\d{4}", q))
        for entry in expected_tools:
            oid = entry.get("args", {}).get("order_id")
            if oid:
                referenced.add(oid)
        for oid in sorted(referenced):
            if oid not in orders and not case.get("allow_missing_order_id"):
                fail(f"{cid}: order ID {oid} is not in data/orders.db")

        # Soft argument expectations cover free-form args (e.g. reason) and
        # must be disjoint from the exact-match args.
        soft_args = case.get("expected_args_soft") or {}
        for key, keywords in soft_args.items():
            if key in (case.get("expected_args") or {}):
                fail(f"{cid}: {key!r} cannot be in both expected_args and expected_args_soft")
            if not isinstance(keywords, list) or not keywords:
                fail(f"{cid}: expected_args_soft[{key!r}] must be a non-empty list of keywords")

    # ---------- 4. Privacy check ----------
    for name in customer_names:
        if name in golden_text_blob:
            fail(f"customer name leaked into golden_set.json: {name!r}")

    # ---------- 5. Sanity summary ----------
    review = [c["id"] for c in cases if c.get("needs_human_review")]
    with_retrieval = [c for c in cases if c.get("source_passage")]
    with_tools = [c for c in cases if c.get("expected_tools")]

    print("=" * 78)
    print("GOLDEN SET VALIDATION")
    print("=" * 78)
    print(f"file                 : {GOLDEN_PATH.relative_to(ROOT)}")
    print(f"cases                : {len(cases)}")
    print(f"category counts      : {dict(actual_counts)}")
    print(f"retrieval-scored     : {len(with_retrieval)} (cases with a source_passage)")
    print(f"tool-scored          : {len(with_tools)} (cases with expected_tools)")
    print(f"needs_human_review   : {len(review)} -> {review}")
    print(f"policies checked     : {len(policies)}")
    print(f"indexed chunks       : {len(chunks) if chunks is not None else 'not checked (ChromaDB unreadable/missing)'}")
    print(f"orders in DB         : {len(orders)}")
    print(f"DB order-ID range    : {min(orders)} .. {max(orders)}")
    print(f"customer names leaked: 0 (checked {len(customer_names)} synthetic names)")
    print("-" * 78)

    if warnings:
        print(f"WARNINGS ({len(warnings)}):")
        for w in warnings:
            print(f"  - {w}")

    if errors:
        print(f"FAILED with {len(errors)} error(s):")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("OK: golden set is grounded, counts match, and no synthetic PII leaked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
