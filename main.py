from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# -----------------------------
# Request Model
# -----------------------------
class ChatRequest(BaseModel):
    message: str
    is_harmful: bool


# -----------------------------
# Root check
# -----------------------------
@app.get("/")
def root():
    return {"status": "Backend running (Fallback AI active)"}


# -----------------------------
# Fallback AI Logic
# -----------------------------
def fallback_ai_reply(message: str, is_harmful: bool) -> str:
    msg = message.lower()

    if is_harmful:
        return (
            "I understand that emotions can be strong, but using hurtful language "
            "can negatively affect others. Let’s try to communicate respectfully."
        )

    if "help" in msg:
        return "I’m here to help. Please tell me what you need assistance with."

    if "hello" in msg or "hi" in msg:
        return "Hello! How can I assist you today?"

    if "thank" in msg:
        return "You're welcome! Let me know if you need anything else."

    return "Thank you for your message. How can I assist you further?"


# -----------------------------
# AI Reply Endpoint
# -----------------------------
@app.post("/ai-reply")
def ai_reply(data: ChatRequest):
    reply = fallback_ai_reply(data.message, data.is_harmful)
    return {"reply": reply}
