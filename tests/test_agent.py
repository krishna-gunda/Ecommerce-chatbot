"""
test_agent.py
-------------
Tests for `agent.build_agent()`: the wiring around the LLM (tools, prompt,
session memory) rather than the model's intelligence.

The LLM, the embedding model and the vector store are replaced with fakes, so
these tests are free and offline:

  * `ScriptedChatModel` returns one canned answer per call and records the
    messages it was given. No API call, no randomness.
  * `agent.Chroma` is replaced by a tiny object whose retriever returns a fixed
    document, so `create_retriever_tool` still has something to wrap.

What is NOT tested here: answer quality. That is Phase 2's job (eval/).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

import agent
from helpers import FakeVectorStore, ScriptedChatModel
from tools import get_order_status


@pytest.fixture()
def fake_agent(monkeypatch):
    """
    Build a real `build_agent()` with fake models.

    Returns (bot, model, built) where `built` counts how many times the LLM
    factory was called.
    """
    documents = [
        Document(
            page_content="Most items can be returned within 30 days of delivery.",
            metadata={"source": "data/policies/return_policy.txt"},
        )
    ]
    model = ScriptedChatModel(responses=["first answer", "second answer", "third answer"])
    builds = {"count": 0}

    def fake_chat_model(*args, **kwargs):  # noqa: ANN001
        builds["count"] += 1
        return model

    monkeypatch.setattr(agent, "ChatOpenAI", fake_chat_model)
    monkeypatch.setattr(agent, "OpenAIEmbeddings", lambda *a, **k: object())
    monkeypatch.setattr(agent, "Chroma", lambda *a, **k: FakeVectorStore(documents))

    return agent.build_agent(), model, builds


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def test_build_agent_returns_an_invocable_with_memory(fake_agent):
    bot, _, _ = fake_agent

    assert hasattr(bot, "invoke")


def test_agent_exposes_only_the_relevant_order_tool(fake_agent):
    """
    Policy search is performed before the model runs, and unrelated order
    actions are withheld from the model for a status-only question.
    """
    bot, model, _ = fake_agent
    bot.invoke(
        {"input": "Where is order ORD1004?"},
        config={"configurable": {"session_id": "tools"}},
    )

    names = [schema["function"]["name"] for schema in model.bound_tools]
    assert names == ["get_order_status"]


def test_retriever_tool_description_covers_all_policy_topics(fake_agent):
    """
    The preflight policy retriever's description records all supported policy
    topics, even though deterministic routing invokes it before the model.
    """
    description = agent.POLICY_TOOL_DESCRIPTION.lower()

    assert "return policy" in description
    assert "refund policy" in description
    assert "shipping policy" in description


def test_system_prompt_is_present(fake_agent):
    """The prompt is the agent's persona and its honesty instruction."""
    bot, model, _ = fake_agent

    bot.invoke({"input": "hello"}, config={"configurable": {"session_id": "s1"}})

    first_message = model.seen_messages[0][0]
    assert isinstance(first_message, SystemMessage)
    assert "customer support" in first_message.content.lower()
    assert "say so honestly" in first_message.content.lower()


def test_policy_is_retrieved_before_the_model_answers(fake_agent):
    bot, model, _ = fake_agent

    bot.invoke(
        {"input": "What's the return window?"},
        config={"configurable": {"session_id": "policy-first"}},
    )

    policy_messages = [
        message.content
        for message in model.seen_messages[0]
        if isinstance(message, SystemMessage)
        and message.content.startswith(
            "Retrieved policy information (authoritative for policy answers):"
        )
    ]
    assert len(policy_messages) == 1
    assert "Most items can be returned within 30 days" in policy_messages[0]
    assert "[Source: data/policies/return_policy.txt]" in policy_messages[0]


def test_policy_follow_up_is_retrieved_but_unrelated_turn_is_not(fake_agent):
    bot, model, _ = fake_agent
    config = {"configurable": {"session_id": "policy-follow-up"}}

    bot.invoke({"input": "Hello"}, config=config)
    bot.invoke({"input": "Can I return it now?"}, config=config)

    first_system_context = [
        message.content
        for message in model.seen_messages[0]
        if isinstance(message, SystemMessage)
        and message.content.startswith(
            "Retrieved policy information (authoritative for policy answers):"
        )
    ]
    follow_up_context = [
        message.content
        for message in model.seen_messages[1]
        if isinstance(message, SystemMessage)
        and message.content.startswith(
            "Retrieved policy information (authoritative for policy answers):"
        )
    ]
    assert first_system_context == ["Retrieved policy information (authoritative for policy answers):\n"]
    assert len(follow_up_context) == 1
    assert "Most items can be returned within 30 days" in follow_up_context[0]


def test_previously_verified_order_status_is_not_offered_again(fake_agent):
    bot, model, _ = fake_agent
    model.responses = [
        "Order ORD1004 is currently 'Shipped'.",
        "I can use the status from above.",
    ]
    config = {"configurable": {"session_id": "reuse-order-status"}}

    bot.invoke({"input": "Where is order ORD1004?"}, config=config)
    bot.invoke({"input": "Can I return it now?"}, config=config)

    names = [schema["function"]["name"] for schema in model.bound_tools]
    assert "get_order_status" not in names
    assert "initiate_return" not in names


def test_stated_payment_method_does_not_offer_redundant_order_details(fake_agent):
    bot, model, _ = fake_agent

    bot.invoke(
        {"input": "ORD1005 was delivered. If I return it, how is the refund paid since I used UPI?"},
        config={"configurable": {"session_id": "provided-payment"}},
    )

    names = [schema["function"]["name"] for schema in model.bound_tools]
    assert "get_order_status" in names
    assert "get_order_details" not in names
    assert "initiate_return" not in names


def test_explicit_return_with_reason_exposes_return_tool_only(fake_agent):
    bot, model, _ = fake_agent

    bot.invoke(
        {"input": "Please start a return for ORD1003 because it is defective."},
        config={"configurable": {"session_id": "explicit-return"}},
    )

    names = [schema["function"]["name"] for schema in model.bound_tools]
    assert names == ["initiate_return"]


def test_hypothetical_return_does_not_expose_state_changing_tool():
    assert not agent.should_initiate_return(
        "If I start a return, when will someone pick up the item?",
        has_order_id=True,
    )
    assert not agent.should_initiate_return(
        "If I return it, how will I get the refund?",
        has_order_id=True,
    )
    assert not agent.should_initiate_return(
        "Could I start a return for ORD1006?",
        has_order_id=True,
    )


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Can I return my headphones?", True),
        ("If I return this, how is the refund paid?", True),
        ("If I start a return, when will someone pick up the item?", True),
        ("If I start a return for ORD1006, what happens?", True),
        ("I cancelled my order. When do I get my money back?", True),
        ("Can I get my order tomorrow if I pay extra?", True),
        ("Does that same window apply to Bluetooth headphones?", True),
        (
            "ORD1027 is still on the way. How long does standard delivery normally take, and when is mine expected?",
            True,
        ),
        ("how many days do i have to retrun a laptpo?", True),
        ("Please start a return for ORD1003; it does not fit.", False),
        ("Where is order ORD1004?", False),
        ("Has order ORD1004 been delivered yet?", False),
        ("ORD1030 out for delivery today?", False),
        ("What's the weather in Hyderabad tomorrow?", False),
        ("Is ORD1013 overdue?", False),
    ],
)
def test_policy_retrieval_routing(question, expected):
    assert agent.should_retrieve_policy(question) is expected


def test_generic_return_search_query_targets_general_return_rule():
    query = agent.policy_search_query("My ORD1006 backpack was delivered. Can I still return it?")

    assert "30 days of delivery" in query
    assert "unused original packaging" in query


def test_refund_query_does_not_get_diluted_by_generic_return_terms():
    query = agent.policy_search_query(
        "ORD1005 was delivered. If I return it, how will I get my refund since I paid by UPI?"
    )

    assert "same bank account" in query
    assert "5 to 7 business days" in query
    assert "general return eligibility" not in query


def test_policy_follow_up_query_uses_the_previous_policy_question():
    query = agent.policy_question_with_history(
        "And if I paid using UPI?",
        ["How long do refunds take?"],
    )

    assert query == "How long do refunds take? And if I paid using UPI?"
    assert agent.should_retrieve_policy(query)


def test_policy_follow_up_with_demonstrative_uses_prior_turn():
    query = agent.policy_question_with_history(
        "Does that same window apply to Bluetooth headphones?",
        ["What is the return window for electronics?"],
    )

    assert query.startswith("What is the return window for electronics?")
    assert agent.should_retrieve_policy(query)


def test_action_only_request_is_not_policy_retrieval():
    assert not agent.should_retrieve_policy(
        "It arrived. Please start a return because the keyboard is defective."
    )


def test_order_lookup_only_turn_does_not_trigger_policy_search():
    assert not agent.should_retrieve_policy("Where is order ORD1004?")


# ---------------------------------------------------------------------------
# Request/response contract
# ---------------------------------------------------------------------------


def test_invoke_returns_output_key(fake_agent):
    """main.py reads `result["output"]`; that key must always exist."""
    bot, _, _ = fake_agent

    result = bot.invoke({"input": "hello"}, config={"configurable": {"session_id": "s1"}})

    assert result["output"] == "first answer"
    assert result["input"] == "hello"


def test_agent_returns_groundedness_fields_with_answer(fake_agent):
    bot, model, _ = fake_agent

    result = bot.invoke(
        {"input": "What's the return window?"},
        config={"configurable": {"session_id": "assessment-fields"}},
    )

    assert result["output"] == "first answer"
    assert isinstance(result["groundedness_score"], int)
    assert result["assessment_status"] in {
        "Highly supported",
        "Mostly supported",
        "Partially supported",
        "Poorly supported",
    }
    assert result["assessment_explanation"]
    assert result["evidence_available"] is True
    assert len(model.seen_messages) == 1


def test_assessment_failure_does_not_discard_agent_answer(fake_agent, monkeypatch):
    bot, _, _ = fake_agent

    def fail_assessment(*args, **kwargs):
        raise RuntimeError("assessment test failure")

    monkeypatch.setattr(agent, "assess_groundedness", fail_assessment)
    result = bot.invoke(
        {"input": "What's the return window?"},
        config={"configurable": {"session_id": "assessment-failure"}},
    )

    assert result["output"] == "first answer"
    assert result["groundedness_score"] is None
    assert result["assessment_status"] == "Assessment unavailable"
    assert result["assessment_explanation"] == (
        "Unable to verify this answer from available sources."
    )
    assert result["evidence_available"] is False


def test_agent_assessment_receives_actual_order_tool_result(
    fake_agent, orders_db_copy, monkeypatch
):
    bot, _, _ = fake_agent
    tool_result = get_order_status.invoke({"order_id": "ORD1004"})

    class ToolResultExecutor:
        def __init__(self, **kwargs):
            pass

        def invoke(self, inputs, config=None):
            return {
                "output": tool_result,
                "intermediate_steps": [
                    (SimpleNamespace(tool="get_order_status"), tool_result)
                ],
            }

    monkeypatch.setattr(agent, "AgentExecutor", ToolResultExecutor)
    result = bot.invoke(
        {"input": "Where is order ORD1004?"},
        config={"configurable": {"session_id": "assessment-tool-evidence"}},
    )

    assert result["groundedness_score"] >= 90
    assert result["evidence_available"] is True


def test_invoke_without_session_id_fails_loudly(fake_agent):
    """
    Memory needs a session. A missing session_id should raise, not silently
    write into a shared default history.
    """
    bot, _, _ = fake_agent

    with pytest.raises(ValueError, match="session_id"):
        bot.invoke({"input": "hello"})


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------


def test_history_is_replayed_on_the_next_turn(fake_agent):
    bot, model, _ = fake_agent
    config = {"configurable": {"session_id": "same-user"}}

    bot.invoke({"input": "where is my order"}, config=config)
    bot.invoke({"input": "can I return it"}, config=config)

    second_call = model.seen_messages[-1]
    contents = [(type(message).__name__, message.content) for message in second_call]

    assert contents[0][0] == "SystemMessage"
    assert (("HumanMessage", "where is my order")) in contents
    assert (("AIMessage", "first answer")) in contents
    assert (("HumanMessage", "can I return it")) in contents


def test_sessions_do_not_share_history(fake_agent):
    bot, model, _ = fake_agent

    bot.invoke({"input": "secret user A question"}, config={"configurable": {"session_id": "a"}})
    bot.invoke({"input": "user B question"}, config={"configurable": {"session_id": "b"}})

    second_user_messages = [
        message.content
        for message in model.seen_messages[-1]
        if isinstance(message, HumanMessage)
    ]

    assert second_user_messages == ["user B question"]


def test_two_agents_do_not_share_history(fake_agent, monkeypatch):
    """
    Session memory lives inside the object returned by build_agent(), so two
    separate builds (for example two worker processes) must be isolated.
    """
    bot_one, _, _ = fake_agent

    documents = [Document(page_content="policy text", metadata={"source": "x.txt"})]
    other_model = ScriptedChatModel(responses=["other answer"])
    monkeypatch.setattr(agent, "ChatOpenAI", lambda *a, **k: other_model)
    monkeypatch.setattr(agent, "Chroma", lambda *a, **k: FakeVectorStore(documents))
    bot_two = agent.build_agent()

    bot_one.invoke({"input": "only in agent one"}, config={"configurable": {"session_id": "shared"}})
    bot_two.invoke({"input": "agent two question"}, config={"configurable": {"session_id": "shared"}})

    seen = [message.content for message in other_model.seen_messages[-1]]
    assert "only in agent one" not in seen
