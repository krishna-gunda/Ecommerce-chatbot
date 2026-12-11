"""
conftest.py
-----------
Shared pytest fixtures for the E-commerce Support Chatbot test suite.

Two rules this file enforces for every test:

1. FROZEN DATA STAYS FROZEN.
   `data/orders.db`, `data/seed_data.py`, the policy files and the committed
   `chroma_db` are hashed before and after the whole test session. If a test
   (or the app) modifies any of them, the session fails. Tests that read or
   change order data always work on a temporary copy.

2. NO NETWORK, NO API COST.
   Anything that would normally call OpenAI is replaced by a deterministic fake
   (see `FakeEmbeddings` in helpers.py and `ScriptedChatModel` in
   tests/test_agent.py). The only test that uses real embeddings is opt-in and
   marked `live`.

Project paths and helpers live in `helpers.py` so test modules can import them
without importing conftest.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

# Make `import tools`, `import agent`, `import helpers`, ... work from any cwd.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Several modules use paths relative to the project root ("data/orders.db").
os.chdir(ROOT)

from helpers import FROZEN_FILES, ORDERS_DB, sha256_of  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def frozen_data_guard():
    """Fail the session if any frozen data file changed while tests ran."""
    before = {rel: sha256_of(ROOT / rel) for rel in FROZEN_FILES}
    yield
    after = {rel: sha256_of(ROOT / rel) for rel in FROZEN_FILES}
    changed = [rel for rel in before if before[rel] != after[rel]]
    assert not changed, (
        "Tests modified frozen project data: "
        + ", ".join(changed)
        + ". Tests must use temporary copies (see tests/conftest.py)."
    )


@pytest.fixture()
def orders_db_copy(tmp_path, monkeypatch):
    """
    A throwaway copy of data/orders.db, wired into `tools.get_db_connection`.

    Every tool opens its own SQLite connection through that one helper, so
    patching the helper redirects all three tools to the copy. The original
    file is only ever read (by `shutil.copyfile`) and is protected by the
    session guard above.
    """
    import tools

    db_copy = tmp_path / "orders.db"
    shutil.copyfile(ORDERS_DB, db_copy)
    monkeypatch.setattr(tools, "get_db_connection", lambda: sqlite3.connect(db_copy))
    return db_copy
