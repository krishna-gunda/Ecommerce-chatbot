"""
helpers.py
----------
Small shared utilities for the test suite: project paths, file hashing, and the
offline embedding fake.

`conftest.py` is loaded with special rules by pytest, so test modules do not
import it. Anything they need to share lives here instead.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

ROOT = Path(__file__).resolve().parents[1]
ORDERS_DB = ROOT / "data" / "orders.db"
SEED_SCRIPT = ROOT / "data" / "seed_data.py"
POLICY_DIR = ROOT / "data" / "policies"
CHROMA_DB = ROOT / "chroma_db"

# Files the project promises never to change during a test run.
FROZEN_FILES = [
    "data/orders.db",
    "data/seed_data.py",
    "data/policies/return_policy.txt",
    "data/policies/refund_policy.txt",
    "data/policies/shipping_policy.txt",
    "chroma_db/chroma.sqlite3",
]


def sha256_of(path: Path) -> str:
    """Hash a file's exact bytes (used to prove nothing was rewritten)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_all(db_path: Path, sql: str, params: tuple = ()):
    """Run a read query against a SQLite file and return all rows."""
    connection = sqlite3.connect(db_path)
    try:
        return connection.execute(sql, params).fetchall()
    finally:
        connection.close()


class FakeEmbeddings(Embeddings):
    """
    Offline stand-in for `OpenAIEmbeddings`.

    It hashes the text into a fixed-length vector: the same text always gets
    the same vector, and different text gets a different one. That is all the
    Chroma/retriever plumbing needs. It is NOT semantically meaningful, so it
    is never used to judge which document is "most relevant".
    """

    def __init__(self, size: int = 16) -> None:
        self.size = size

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [byte / 255.0 for byte in digest[: self.size]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class ScriptedChatModel(BaseChatModel):
    """
    A chat model that answers from a fixed script and remembers what it saw.

    It deliberately never asks for a tool: a plain AIMessage is how a real model
    says "I am done, here is the final answer". `bind()` records the tool
    schemas the agent sent, which lets tests check the agent's wiring without
    calling OpenAI.
    """

    responses: list[str] = Field(default_factory=list)
    seen_messages: list[list[Any]] = Field(default_factory=list)
    bound_tools: list[dict] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-chat-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001
        self.seen_messages.append(list(messages))
        text = self.responses.pop(0) if self.responses else "No scripted response left."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def bind(self, **kwargs):  # noqa: ANN001
        """
        `create_openai_tools_agent` binds tools with `llm.bind(tools=[...])`.

        Returning `self` keeps the pipeline runnable while recording the tools,
        so the test can assert which tools and descriptions the model saw.
        """
        if "tools" in kwargs:
            self.bound_tools = kwargs["tools"]
        return self


class FakeRetriever:
    """Minimal stand-in for the Chroma retriever used by the policy tool."""

    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents

    def invoke(self, query, config=None):  # noqa: ANN001
        return self.documents


class FakeVectorStore:
    """Minimal stand-in for `Chroma`: only `as_retriever` is used by agent.py."""

    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.search_kwargs: dict | None = None

    def as_retriever(self, search_kwargs=None):  # noqa: ANN001
        self.search_kwargs = search_kwargs
        k = (search_kwargs or {}).get("k", 3)
        return FakeRetriever(self.documents[:k])
