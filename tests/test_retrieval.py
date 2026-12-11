"""
test_retrieval.py
-----------------
Tests for the RAG half of the app: the policy documents, the chunking, the
vector store, and the retriever that `agent.py` turns into the
`search_store_policies` tool.

Cost rule: no test here calls OpenAI by default.
  * The committed `chroma_db` is read through a temporary copy, so the real
    store is never locked or modified.
  * Building a vector store from scratch uses `FakeEmbeddings` (see conftest).
  * The one test that needs real semantic similarity is opt-in:

        RUN_LIVE_TESTS=1 python -m pytest tests/test_retrieval.py

    It makes a single embedding call (about $0.0000004) and is skipped by
    default so normal runs are free and offline.

A note on chunking: `build_vectorstore.py` builds the index with
chunk_size=500, chunk_overlap=50 and a specific separator list. The tests below
repeat that configuration on purpose. If someone changes the build script, the
"committed index matches the policy files" test is the thing that fails, which
is exactly the reminder we want before the index silently drifts.
"""

from __future__ import annotations

import os
import shutil
from collections import Counter
from pathlib import Path

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import create_retriever_tool
from langchain_text_splitters import RecursiveCharacterTextSplitter

from helpers import CHROMA_DB, POLICY_DIR

COLLECTION_NAME = "ecommerce_policies"

# Must match build_vectorstore.py.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

POLICY_FILES = ["refund_policy.txt", "return_policy.txt", "shipping_policy.txt"]

# Documented in Phase 1/2: 3 documents become 14 chunks.
EXPECTED_CHUNKS_PER_FILE = {
    "refund_policy.txt": 5,
    "return_policy.txt": 4,
    "shipping_policy.txt": 5,
}


def make_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=SEPARATORS
    )


@pytest.fixture(scope="module")
def policy_chunks() -> list[Document]:
    """Split the real policy files exactly the way build_vectorstore.py does."""
    splitter = make_splitter()
    chunks: list[Document] = []
    for path in sorted(POLICY_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for piece in splitter.split_text(text):
            chunks.append(Document(page_content=piece, metadata={"source": str(path)}))
    return chunks


@pytest.fixture()
def chroma_copy(tmp_path) -> Path:
    """A temporary copy of the committed vector store (never the original)."""
    destination = tmp_path / "chroma_db"
    shutil.copytree(CHROMA_DB, destination)
    return destination


# ---------------------------------------------------------------------------
# The policy corpus and the chunking step
# ---------------------------------------------------------------------------


def test_three_policy_documents_exist():
    found = sorted(path.name for path in POLICY_DIR.glob("*.txt"))

    assert found == POLICY_FILES
    for name in found:
        assert (POLICY_DIR / name).read_text(encoding="utf-8").strip(), f"{name} is empty"


def test_chunking_produces_the_expected_chunks(policy_chunks):
    """
    Pins the chunk count per document. This is a regression guard: a change to
    the splitter settings usually changes the chunk count, and that changes
    what the retriever can find.
    """
    per_file = Counter(Path(doc.metadata["source"]).name for doc in policy_chunks)

    assert len(policy_chunks) == 14
    assert dict(per_file) == EXPECTED_CHUNKS_PER_FILE


def test_chunks_respect_the_size_limit(policy_chunks):
    assert all(len(doc.page_content) <= CHUNK_SIZE for doc in policy_chunks)


def test_important_policy_facts_survive_chunking(policy_chunks):
    """
    If a chunk boundary ever cuts a key fact in half, retrieval can never return
    it. These are the facts the golden set depends on most.
    """
    corpus = "\n".join(doc.page_content for doc in policy_chunks)

    for fact in [
        "returned within 30 days of delivery",
        "shorter return window of 10 days",
        "returned within 15 days",
        "pickup is scheduled within 2 to 4 business days",
        "credited to the same bank account",
        "ship only within India",
        "5 to 7 business days",
    ]:
        assert fact in corpus, f"policy fact lost during chunking: {fact!r}"


# ---------------------------------------------------------------------------
# The committed vector store
# ---------------------------------------------------------------------------


def test_committed_store_contains_the_same_chunks(chroma_copy, policy_chunks):
    """
    The store that ships with the repo must contain exactly the chunks the
    current policy files produce. This catches "edited a .txt but forgot to
    rebuild" and "rebuilt with different settings" without needing embeddings.
    """
    import chromadb

    client = chromadb.PersistentClient(path=str(chroma_copy))
    collection = client.get_collection(COLLECTION_NAME)
    stored = collection.get(include=["documents", "metadatas"])

    assert collection.name == COLLECTION_NAME
    assert len(stored["ids"]) == 14
    # Compare as multisets: Chroma does not promise an order for get().
    assert Counter(stored["documents"]) == Counter(doc.page_content for doc in policy_chunks)

    stored_files = Counter(Path(meta["source"]).name for meta in stored["metadatas"])
    assert dict(stored_files) == EXPECTED_CHUNKS_PER_FILE


def test_every_policy_file_is_represented(chroma_copy):
    import chromadb

    client = chromadb.PersistentClient(path=str(chroma_copy))
    collection = client.get_collection(COLLECTION_NAME)
    stored = collection.get(include=["metadatas"])
    sources = {Path(meta["source"]).name for meta in stored["metadatas"]}

    assert sources == set(POLICY_FILES)


# ---------------------------------------------------------------------------
# The retriever and the retriever tool
# ---------------------------------------------------------------------------


@pytest.fixture()
def temp_store(tmp_path, policy_chunks) -> Chroma:
    """A small, offline vector store built from the real policy chunks."""
    from helpers import FakeEmbeddings

    return Chroma.from_documents(
        documents=policy_chunks,
        embedding=FakeEmbeddings(),
        collection_name="test_policies",
        persist_directory=str(tmp_path / "store"),
    )


def test_retriever_returns_three_documents_with_source_metadata(temp_store):
    """
    agent.py configures the retriever with k=3 and later relies on the
    `source` metadata. Both are pinned here.
    """
    retriever = temp_store.as_retriever(search_kwargs={"k": 3})

    documents = retriever.invoke("return window")

    assert len(documents) == 3
    assert all(isinstance(doc, Document) for doc in documents)
    assert all(Path(doc.metadata["source"]).name in POLICY_FILES for doc in documents)


def test_retriever_tool_returns_readable_policy_text(temp_store):
    """
    `create_retriever_tool` is what the agent actually calls. Its output is a
    plain string of the retrieved chunks (the LLM reads this), so it must not
    be empty or a raw object repr.
    """
    query = "how long do refunds take"
    retriever = temp_store.as_retriever(search_kwargs={"k": 3})
    tool = create_retriever_tool(
        retriever,
        name="search_store_policies",
        description="Search store policies.",
    )

    result = tool.invoke(query)

    # The tool joins the retrieved chunks with a blank line. Comparing against
    # the same retriever proves the tool passes real policy text through, and
    # does not depend on which chunks the fake embeddings happen to rank first.
    documents = retriever.invoke(query)
    assert isinstance(result, str)
    assert result == "\n\n".join(document.page_content for document in documents)
    assert len(result) > 100


# ---------------------------------------------------------------------------
# Opt-in: real embeddings, real similarity search
# ---------------------------------------------------------------------------


@pytest.mark.live
@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TESTS") != "1" or not os.environ.get("OPENAI_API_KEY"),
    reason="opt-in only: set RUN_LIVE_TESTS=1 (needs OPENAI_API_KEY, tiny cost)",
)
def test_live_semantic_search_finds_the_electronics_return_window(chroma_copy):
    """
    The only test that proves semantic retrieval really works. It asks the
    question a customer would ask and expects the "10 days" electronics rule in
    the top 3 chunks. It runs against a temporary copy of the store.
    """
    import chromadb
    from langchain_openai import OpenAIEmbeddings

    client = chromadb.PersistentClient(path=str(chroma_copy))
    store = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
    )

    documents = store.similarity_search("What is the return window for electronics?", k=3)
    joined = "\n".join(doc.page_content for doc in documents)

    assert "10 days" in joined
    assert any(Path(doc.metadata["source"]).name == "return_policy.txt" for doc in documents)
