"""
main.py
-------
This is the FastAPI backend. It exposes a single /chat endpoint that the
Streamlit frontend (or anything else) can call.

Run it with:
    uvicorn main:app --reload

Then visit http://127.0.0.1:8000/docs to test it directly in the browser.
"""

from fastapi import FastAPI
from pydantic import BaseModel
from agent import build_agent
from groundedness import unavailable_assessment

app = FastAPI(title="E-commerce Support Bot API")

# Build the agent once when the server starts (not on every request -
# that would be slow and wasteful).
bot = build_agent()


# This defines what the incoming request JSON should look like:
# { "message": "...", "session_id": "..." }
class ChatRequest(BaseModel):
    message: str
    session_id: str = "default_user"   # lets different users have separate memory


class ChatResponse(BaseModel):
    reply: str
    answer: str
    groundedness_score: int | None
    assessment_status: str
    assessment_explanation: str
    evidence_available: bool


@app.get("/")
def root():
    return {"status": "E-commerce Support Bot API is running"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    result = bot.invoke(
        {"input": request.message},
        config={"configurable": {"session_id": request.session_id}}
    )
    assessment = {
        key: result.get(key)
        for key in (
            "groundedness_score",
            "assessment_status",
            "assessment_explanation",
            "evidence_available",
        )
    }
    if assessment["assessment_status"] is None:
        assessment = unavailable_assessment()
    answer = result["output"]
    return ChatResponse(reply=answer, answer=answer, **assessment)
