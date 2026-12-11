from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def test_each_assistant_message_renders_its_own_assessment():
    app = AppTest.from_file(str(ROOT / "app_streamlit.py"))
    app.session_state["bot"] = object()
    app.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "First answer",
            "groundedness_score": 92,
            "assessment_status": "Highly supported",
            "assessment_explanation": "Supported by policy evidence.",
            "evidence_available": True,
        },
        {
            "role": "assistant",
            "content": "Second answer",
            "groundedness_score": 61,
            "assessment_status": "Partially supported",
            "assessment_explanation": "Some details were not matched.",
            "evidence_available": True,
        },
        {
            "role": "assistant",
            "content": "Third answer",
            "groundedness_score": None,
            "assessment_status": "Assessment unavailable",
            "assessment_explanation": "Unable to verify this answer from available sources.",
            "evidence_available": False,
        },
    ]

    app.run()

    assert not app.exception
    assert [metric.value for metric in app.metric] == ["92/100", "61/100"]
    rendered_text = "\n".join(
        element.value
        for element in [*app.markdown, *app.caption, *app.text]
        if hasattr(element, "value")
    )
    assert "Highly supported" in rendered_text
    assert "Partially supported" in rendered_text
    assert "Assessment unavailable" in rendered_text
    assert "Evidence available: Yes" in rendered_text
    assert "Evidence available: No" in rendered_text
    assert "Supported by policy evidence." in rendered_text
    assert "Some details were not matched." in rendered_text
