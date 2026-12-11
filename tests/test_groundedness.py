from pathlib import Path

from groundedness import Evidence, assess_groundedness
from tools import get_order_details, get_order_status


def test_policy_answer_supported_by_retrieved_text_scores_high():
    assessment = assess_groundedness(
        "What is the electronics return window?",
        "Electronics return requests must be made within 10 days after delivery.",
        [
            Evidence(
                "Electronics return requests must be made within 10 days after delivery.",
                "return_policy.txt",
            )
        ],
    )

    assert assessment["groundedness_score"] >= 90
    assert assessment["assessment_status"] == "Highly supported"
    assert assessment["evidence_available"] is True


def test_general_return_question_uses_general_rule_not_category_windows():
    policy_text = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "policies"
        / "return_policy.txt"
    ).read_text(encoding="utf-8")
    answer = assess_groundedness(
        "What is your return policy?",
        "Most items can be returned within 30 days of delivery.",
        [Evidence(policy_text, "return_policy.txt")],
    )
    wrong_window = assess_groundedness(
        "What is your return policy?",
        "Most items can be returned within 15 days of delivery.",
        [Evidence(policy_text, "return_policy.txt")],
    )

    assert answer["groundedness_score"] >= 90
    assert wrong_window["groundedness_score"] <= 49


def test_unsupported_claim_reduces_the_groundedness_score():
    evidence = Evidence(
        "Electronics return requests must be made within 10 days after delivery.",
        "return_policy.txt",
    )
    supported = assess_groundedness(
        "What is the electronics return window?",
        "Electronics return requests must be made within 10 days after delivery.",
        [evidence],
    )
    unsupported = assess_groundedness(
        "What is the electronics return window?",
        "Electronics return requests must be made within 10 days after delivery, "
        "and shipping fees are refunded worldwide.",
        [evidence],
    )

    assert unsupported["groundedness_score"] < supported["groundedness_score"]
    assert unsupported["assessment_status"] != "Highly supported"


def test_contradictory_category_window_is_capped_against_full_policy():
    policy_text = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "policies"
        / "return_policy.txt"
    ).read_text(encoding="utf-8")
    assessment = assess_groundedness(
        "What is the laptop return window?",
        "Laptops can be returned within 30 days of delivery.",
        [Evidence(policy_text, "return_policy.txt")],
    )

    assert assessment["groundedness_score"] <= 49
    assert assessment["assessment_status"] == "Poorly supported"
    assert "30 days" in assessment["assessment_explanation"]
    assert "10 days" in assessment["assessment_explanation"]


def test_category_window_answer_is_not_confused_with_general_window():
    policy_text = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "policies"
        / "return_policy.txt"
    ).read_text(encoding="utf-8")
    assessment = assess_groundedness(
        "What is the laptop return window?",
        "Laptops can be returned within 10 days of delivery.",
        [Evidence(policy_text, "return_policy.txt")],
    )

    assert assessment["groundedness_score"] >= 75
    assert assessment["assessment_status"] != "Poorly supported"


def test_order_answer_is_checked_against_actual_tool_result(orders_db_copy):
    tool_result = get_order_status.invoke({"order_id": "ORD1004"})
    assessment = assess_groundedness(
        "Where is order ORD1004?",
        tool_result,
        [Evidence(tool_result, "get_order_status")],
    )

    assert assessment["groundedness_score"] >= 90
    assert assessment["evidence_available"] is True


def test_unsupported_order_amount_is_detected_against_tool_result(orders_db_copy):
    tool_result = get_order_details.invoke({"order_id": "ORD1016"})
    assessment = assess_groundedness(
        "How much did I pay for order ORD1016?",
        "Order ORD1016 cost Rs. 1.00.",
        [Evidence(tool_result, "get_order_details")],
    )

    assert assessment["groundedness_score"] <= 49
    assert "Rs. 1" in assessment["assessment_explanation"]


def test_unsupported_delivery_date_is_detected_against_tool_result(orders_db_copy):
    tool_result = get_order_status.invoke({"order_id": "ORD1004"})
    assessment = assess_groundedness(
        "What is the expected delivery date for order ORD1004?",
        "The expected delivery date is July 8, 2026.",
        [Evidence(tool_result, "get_order_status")],
    )

    assert assessment["groundedness_score"] <= 49
    assert "2026-07-08" in assessment["assessment_explanation"]
    assert "2026-07-07" in assessment["assessment_explanation"]


def test_irrelevant_evidence_returns_unavailable_assessment():
    assessment = assess_groundedness(
        "What is the weather in Hyderabad?",
        "It will be sunny tomorrow.",
        [Evidence("Electronics returns are allowed within 10 days.", "return_policy.txt")],
    )

    assert assessment == {
        "groundedness_score": None,
        "assessment_status": "Assessment unavailable",
        "assessment_explanation": "Unable to verify this answer from available sources.",
        "evidence_available": False,
    }


def test_source_labelled_policy_context_can_be_reused():
    from groundedness import policy_evidence_from_context

    evidence = policy_evidence_from_context(
        "Electronics returns: 10 days.\n[Source: data/policies/return_policy.txt]"
    )

    assert evidence == [
        Evidence(
            "Electronics returns: 10 days.",
            "data/policies/return_policy.txt",
        )
    ]
