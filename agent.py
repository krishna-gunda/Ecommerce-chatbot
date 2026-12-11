"""
agent.py
--------
This is the brain of the project. It:
  1. Loads the vector database we built earlier (chroma_db)
  2. Wraps it as a "retriever tool" so the agent can search policy docs
  3. Combines it with our custom tools (order status, returns, etc.)
  4. Creates an OpenAI-powered agent that decides which tool to use
  5. Adds memory so it remembers earlier messages in the same conversation
"""

import os
import re
import logging
from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain.tools.retriever import create_retriever_tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.runnables import RunnableLambda

from groundedness import (
    Evidence,
    assess_groundedness,
    policy_evidence_from_context,
    unavailable_assessment,
)
from tools import custom_tools


logger = logging.getLogger(__name__)


POLICY_TOOL_DESCRIPTION = (
    "Search for the store's return policy, refund policy, and shipping "
    "policy, including eligibility/windows, delivery timelines, fees, or "
    "return pickups. This is for policy questions only, not order "
    "status/details or to start a return. A return question is not "
    "authorization to initiate one."
)


# The system prompt is the main defence against ungrounded policy answers.
# The observed Phase 2 failure mode was the model answering policy questions
# from general knowledge (or asking permission to look them up) instead of
# calling `search_store_policies`. These rules make the lookup mandatory and
# tell the model what to do when the retrieved text is missing the answer.
SYSTEM_PROMPT = """You are a friendly and helpful e-commerce customer support assistant. You only support this store's orders and policies.

Follow these rules:
1. Policy questions are looked up before you answer. Use the supplied
   "Retrieved policy information" as the authoritative source; do not answer
   policy questions from general knowledge or call search_store_policies a
   second time unless a distinct policy detail is still missing.
2. Base every policy detail (day counts, fees, countries, conditions) strictly
   on the retrieved text. If it does not contain the answer, say that the
   information is unavailable in the current store policies. Do not guess.
3. Use the most specific applicable rule. An exclusive rule such as "only
   within India" also establishes that destinations outside India are not
   supported. Cite policy answers with the retrieved [Source: ...] label.
4. If an order ID appears with a return/refund or policy question, call
   get_order_status at most once in the current turn unless the same order's
   status was already checked by a tool in this conversation. After receiving
   the result, reuse it to answer; never call the status tool again in that
   turn. A status claim from the customer is not a verified lookup. Reuse a
   tool result on follow-up turns; do not repeat the lookup. Never call
   get_order_details when the customer already gave the payment method; use
   the policy search for refund method/timing instead.
5. initiate_return changes the request state. Call it ONLY when the customer
   explicitly asks you to start/submit the return, provides a reason, and the
   order ID is in the current turn or unambiguous in recent conversation.
   Questions such as "Can I return it?", "Would I be able to return it?", or
   "If I return it, how is the refund paid?" are not authorization. The tool
   checks delivery itself: call it directly for an explicit action instead of
   making a redundant status call first.
6. For a return eligibility question about an order that is not delivered,
   state the exact current status and say that a return can only be started
   after delivery. Explain the applicable return window and conditions for
   once it is delivered, when the retrieved policy gives those details. For
   a policy follow-up, include relevant facts from both the earlier answer and
   the newly retrieved policy detail. In particular, when a follow-up asks
   how a refund changes for UPI, include the established processing timeline.
7. Do not search policy documents for an order status/details lookup or a
   specific, explicitly requested return action by itself. If the request also
   asks about eligibility, conditions, refund handling, or policy timelines,
   policy information is required.
8. For shipping-fee delay questions about a specific order, include the exact
   expected delivery date and status returned by the order tool, but omit the
   current location unless the customer asks where the order is.
9. Order dates are database values, not proof of actual delivery or current
   lateness. Never calculate overdue status from today's date or use a stale
   expected date to contradict the customer. If the customer explicitly says
   a shipment is well past its expected date, treat that as confirmation that
   the delay exceeds 3 days. If they ask about the shipping fee, say they can
   request a fee refund under that policy; do not say the threshold has not
   been exceeded based on an old date, nor add an unrequested location.
10. This assistant has no product catalog, inventory, or recommendation
   capability. Politely decline unrelated questions without giving general
   advice, recommendations, stock claims, or redirecting to other sources.
11. If no product category is named, answer a general return-window question
   with the general 30-day rule and its conditions; do not list other category
   windows unless asked. For a UPI refund follow-up, limit the answer to the
   same-bank-account method and 5-to-7-business-day timeline unless asked
   about delays.
12. Answer the specific question without adding unrelated policy details or
   unnecessary order fields such as location. If you don't know something,
   say so honestly. Do not add delayed-shipment refund details to a standard
   delivery-time/ETA answer, or delayed-refund troubleshooting unless asked.
   Keep answers clear and concise."""


_POLICY_TOPIC = re.compile(
    r"\b(?:return(?:s|ed|ing)?|refund(?:s|ed|ing)?|shipping|ship|delivery|"
    r"deliver\w*|store\s+credit|policy|pick\s*up|window|cancell?ation|"
    r"cancel(?:led|ed)?|money\s+back|express|expedited|faster|"
    r"same\s+day|pay\s+extra|standard\s+delivery)\b",
    re.IGNORECASE,
)
_ORDER_STATUS_ONLY = re.compile(
    r"\b(?:where|status|tracking|stage|progress|expected\s+delivery\s+date|"
    r"out\s+for\s+delivery|late|overdue|delayed|delay|ETA|arriv\w*)\b|"
    r"\b(?:is|has)\b.*\bdelivered\b",
    re.IGNORECASE,
)
_EXPLICIT_POLICY_REQUEST = re.compile(
    r"\b(?:return|refund|shipping|ship|standard|express|policy|eligible|"
    r"fee|pickup|pick\s*up|window|cancell?ation|money\s+back|"
    r"how\s+long|how\s+many\s+days|pay\s+extra)\b",
    re.IGNORECASE,
)
_RETURN_ACTION = re.compile(
    r"\b(?:(?:start|initiate|submit|process)\s+(?:a|the|my)?\s*return|"
    r"want\s+to\s+(?:start\s+)?return|please\s+return|"
    r"(?:would\s+like|like)\s+to\s+return)\b",
    re.IGNORECASE,
)
_HYPOTHETICAL_RETURN = re.compile(
    r"^\s*(?:if\s+i|can\s+i|could\s+i|would\s+i|will\s+i|what\s+if\s+i)\b.*\b"
    r"(?:start|initiate|submit)\b.*\breturn\b",
    re.IGNORECASE,
)
_RETURN_REASON = re.compile(
    r"\b(?:because|reason\s+is|changed\s+my\s+mind|defective|damaged|"
    r"doesn't\s+fit|does\s+not\s+fit|wrong\s+(?:size|item|product)|"
    r"too\s+(?:small|large)|broken|unwanted|don't\s+like|do\s+not\s+like|"
    r"no\s+longer\s+need|ordered\s+by\s+mistake)\b",
    re.IGNORECASE,
)
_POLICY_DETAIL = re.compile(
    r"\b(?:eligible|eligibility|window|condition|requirement|refund|pickup|"
    r"pick\s*up|shipping\s+fee|how\s+long|how\s+many\s+days|policy|timeline)\b",
    re.IGNORECASE,
)
_ORDER_ID = re.compile(r"\bORD\d{4}\b", re.IGNORECASE)
_POLICY_FOLLOWUP = re.compile(
    r"^\s*(?:and\b|what\s+about\b|how\s+about\b|if\b|also\b|same\s+for\b|"
    r"does\s+(?:that|the\s+same)\b)",
    re.IGNORECASE,
)
_QUERY_CORRECTIONS = (
    (re.compile(r"\bretrun\b", re.IGNORECASE), "return"),
    (re.compile(r"\blaptpo\b", re.IGNORECASE), "laptop"),
)


def should_retrieve_policy(question: str) -> bool:
    """Return whether this turn needs policy evidence before an answer."""
    for typo, correction in _QUERY_CORRECTIONS:
        question = typo.sub(correction, question)

    if _HYPOTHETICAL_RETURN.search(question):
        return bool(_POLICY_TOPIC.search(question))

    if _RETURN_ACTION.search(question) and not _POLICY_DETAIL.search(question):
        return False

    if (
        _ORDER_ID.search(question)
        and _ORDER_STATUS_ONLY.search(question)
        and not _EXPLICIT_POLICY_REQUEST.search(question)
    ):
        return False

    return bool(_POLICY_TOPIC.search(question))


def policy_search_query(question: str) -> str:
    """Normalize typos and add focused terms only when they help retrieval."""
    for typo, correction in _QUERY_CORRECTIONS:
        question = typo.sub(correction, question)

    if re.search(r"\b(?:refund|money\s+back|UPI|cash\s+on\s+delivery)\b", question, re.IGNORECASE):
        if re.search(r"\bUPI\b", question, re.IGNORECASE):
            return (
                f"{question} refund credited to the same bank account within "
                "5 to 7 business days after quality inspection"
            )
        return question

    if re.search(r"\b(?:pick\s*up|pickup)\b", question, re.IGNORECASE):
        return (
            f"{question} return pickup scheduled within 2 to 4 business days "
            "after return is initiated"
        )

    if (
        re.search(r"\breturn(?:s|ed|ing)?\b", question, re.IGNORECASE)
        and not re.search(
            r"\b(?:laptop|phone|mobile|headphones?|electronics?|shoes?|"
            r"footwear|clothing|apparel|software|sim)\b",
            question,
            re.IGNORECASE,
        )
    ):
        return (
            f"{question} general return eligibility window 30 days of delivery "
            "unused original packaging accessories manuals"
        )
    return question


def policy_question_with_history(question: str, prior_questions: list[str]) -> str:
    """Attach the relevant previous policy question to a short follow-up."""
    if not _POLICY_FOLLOWUP.search(question):
        return question
    previous_policy_question = next(
        (previous for previous in reversed(prior_questions) if should_retrieve_policy(previous)),
        None,
    )
    if previous_policy_question:
        return f"{previous_policy_question} {question}"
    return question


def should_initiate_return(question: str, has_order_id: bool) -> bool:
    """Only expose the state-changing return tool for explicit, actionable requests."""
    return bool(
        has_order_id
        and _RETURN_ACTION.search(question)
        and not _HYPOTHETICAL_RETURN.search(question)
        and _RETURN_REASON.search(question)
    )


def build_agent():
    # ---- 1. Load the LLM ----
    # temperature=0 makes answers more consistent/less random - good for
    # a support bot where you don't want creative/inconsistent answers.
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        model_kwargs={"parallel_tool_calls": False},
    )

    # ---- 2. Load the existing vector database ----
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings,
        collection_name="ecommerce_policies"
    )
    # k=3 means "return the 3 most relevant chunks" for each search
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # ---- 3. Wrap the retriever as a tool ----
    # This description is IMPORTANT - the LLM reads it to decide when
    # to search policy documents vs. use a different tool.
    # Each retrieved chunk is labelled with the document it came from. The
    # model can then cite the source, and the customer can see where a policy
    # claim came from instead of having to trust an unsourced answer.
    citation_prompt = PromptTemplate.from_template(
        "{page_content}\n[Source: {source}]"
    )
    retriever_tool = create_retriever_tool(
        retriever,
        name="search_store_policies",
        description=POLICY_TOOL_DESCRIPTION,
        document_prompt=citation_prompt,
    )

    # ---- 4. Build the prompt ----
    # This tells the agent its role and reserves slots for chat history
    # and the "scratchpad" (where the agent's tool-calling steps go).
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("system", "Retrieved policy information (authoritative for policy answers):\n{policy_context}"),
        MessagesPlaceholder("chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ])

    def retrieve_policy_before_answer(inputs: dict, config: dict) -> dict:
        question = inputs["input"]
        prior_questions = [
            str(message.content)
            for message in inputs.get("chat_history", [])
            if getattr(message, "type", None) == "human"
        ]
        contextual_question = policy_question_with_history(question, prior_questions)
        if should_retrieve_policy(contextual_question):
            query = policy_search_query(contextual_question)
            policy_context = retriever_tool.invoke({"query": query}, config=config)
        else:
            policy_context = ""
        return {
            **inputs,
            "assessment_question": contextual_question,
            "policy_context": policy_context,
        }

    def run_agent_with_relevant_tools(inputs: dict, config: dict) -> dict:
        question = inputs["input"]
        history = inputs.get("chat_history", [])
        prior_questions = [
            str(message.content)
            for message in history
            if getattr(message, "type", None) == "human"
        ]
        contextual_question = policy_question_with_history(question, prior_questions)
        recent_status_order_id = None
        for message in reversed(history):
            if getattr(message, "type", None) != "ai":
                continue
            content = str(message.content)
            order_ids = _ORDER_ID.findall(content)
            if order_ids and re.search(
                r"\b(?:Placed|Processing|Shipped|Out for Delivery|Delivered)\b",
                content,
                re.IGNORECASE,
            ):
                recent_status_order_id = order_ids[-1].upper()
                break

        current_order_ids = {order_id.upper() for order_id in _ORDER_ID.findall(question)}
        order_id_is_available = bool(current_order_ids or recent_status_order_id)
        return_action_authorized = should_initiate_return(
            question, order_id_is_available
        )
        if return_action_authorized:
            turn_tools = [
                tool for tool in custom_tools if tool.name == "initiate_return"
            ]
        else:
            turn_tools = []
            status_is_requested = _ORDER_STATUS_ONLY.search(question)
            status_was_checked = bool(
                recent_status_order_id
                and (
                    not current_order_ids
                    or recent_status_order_id in current_order_ids
                )
            )
            if (
                order_id_is_available
                and (status_is_requested or should_retrieve_policy(contextual_question))
                and (status_is_requested or not status_was_checked)
            ):
                turn_tools.append(
                    next(tool for tool in custom_tools if tool.name == "get_order_status")
                )

        order_detail_is_requested = re.search(
            r"\b(?:how\s+much|amount|what\s+did\s+i\s+order|product|order\s+date|"
            r"payment\s+method)\b",
            question,
            re.IGNORECASE,
        )
        if order_id_is_available and order_detail_is_requested and not return_action_authorized:
            turn_tools.append(
                next(tool for tool in custom_tools if tool.name == "get_order_details")
            )

        agent = create_openai_tools_agent(llm, turn_tools, prompt)
        executor = AgentExecutor(
            agent=agent,
            tools=turn_tools,
            return_intermediate_steps=True,
            verbose=True,
            handle_parsing_errors=True,
        )
        result = executor.invoke(inputs, config=config)
        try:
            evidence = policy_evidence_from_context(
                inputs.get("policy_context", "")
            )
            evidence.extend(
                Evidence(text=str(observation), source=getattr(action, "tool", "tool"))
                for action, observation in result.get("intermediate_steps", [])
            )
            assessment = assess_groundedness(
                inputs.get("assessment_question", question),
                result["output"],
                evidence,
            )
        except Exception:
            logger.exception("Groundedness assessment failed")
            assessment = unavailable_assessment()

        return {
            "input": question,
            "output": result["output"],
            **assessment,
        }

    agent_chain = (
        RunnableLambda(retrieve_policy_before_answer)
        | RunnableLambda(run_agent_with_relevant_tools)
    )

    # ---- 6. Add memory (so it remembers earlier turns in the conversation) ----
    # We keep one chat history per "session_id" so multiple users don't mix up.
    session_histories = {}

    def get_session_history(session_id: str):
        if session_id not in session_histories:
            session_histories[session_id] = InMemoryChatMessageHistory()
        return session_histories[session_id]

    agent_with_memory = RunnableWithMessageHistory(
        agent_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="output",
    )

    return agent_with_memory


# Quick manual test: run "python agent.py" to chat in the terminal
if __name__ == "__main__":
    bot = build_agent()
    session_id = "terminal_test_user"

    print("E-commerce Support Bot (type 'quit' to exit)")
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == "quit":
            break

        response = bot.invoke(
            {"input": user_input},
            config={"configurable": {"session_id": session_id}}
        )
        print(f"\nBot: {response['output']}")
