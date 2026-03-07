from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import os
from pathlib import Path
import requests
from datetime import datetime, timezone

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
APP_TITLE = "AI Chatbot Project"
APP_REFERER = os.getenv("APP_REFERER", "http://localhost")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "openai/gpt-4o-mini")
DEFAULT_SYSTEM_PROMPT = os.getenv(
    "DEFAULT_SYSTEM_PROMPT",
    "You are a helpful AI assistant.",
)
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "12"))

class ChatTurn(BaseModel):
    role: str
    content: str

class Message(BaseModel):
    message: str = Field(min_length=1)
    history: list[ChatTurn] = Field(default_factory=list)
    system_prompt: str | None = None

def request_openrouter(method: str, path: str, **kwargs: Any) -> requests.Response:
    response = requests.request(
        method,
        f"{OPENROUTER_BASE_URL}{path}",
        timeout=30,
        **kwargs,
    )
    response.raise_for_status()
    return response

def normalize_error_detail(detail: Any) -> str:
    if isinstance(detail, str):
        return detail
    if isinstance(detail, dict):
        for key in ("message", "detail", "error"):
            value = detail.get(key)
            if isinstance(value, str) and value.strip():
                return value
            if isinstance(value, dict):
                nested = normalize_error_detail(value)
                if nested:
                    return nested
        return str(detail)
    if isinstance(detail, list):
        messages = [normalize_error_detail(item) for item in detail]
        return "; ".join(message for message in messages if message)
    return str(detail)

@app.get("/models")
def get_models():
    return {
        "data": [
            {
                "id": DEFAULT_MODEL,
                "name": DEFAULT_MODEL,
            }
        ]
    }

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model": DEFAULT_MODEL,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

@app.get("/config")
def get_config():
    return {
        "model": DEFAULT_MODEL,
        "defaultSystemPrompt": DEFAULT_SYSTEM_PROMPT,
        "maxHistoryMessages": MAX_HISTORY_MESSAGES,
    }

@app.post("/chat")
async def chat(data: Message):
    if not OPENROUTER_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="OPENROUTER_API_KEY is not configured. Add it to backend/.env.",
        )

    user_message = data.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    system_prompt = (data.system_prompt or DEFAULT_SYSTEM_PROMPT).strip()
    history_messages: list[dict[str, str]] = []

    for item in data.history[-MAX_HISTORY_MESSAGES:]:
        role = item.role.strip().lower()
        content = item.content.strip()
        if role not in {"user", "assistant"} or not content:
            continue
        history_messages.append({"role": role, "content": content})

    try:
        response = request_openrouter(
            "POST",
            "/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": APP_REFERER,
                "X-Title": APP_TITLE,
            },
            json={
                "model": DEFAULT_MODEL,
                "messages": (
                    [{"role": "system", "content": system_prompt}]
                    + history_messages
                    + [{"role": "user", "content": user_message}]
                ),
            },
        )

        result = response.json()
        choice = result.get("choices", [{}])[0]
        message_content = choice.get("message", {}).get("content")
        content = ""

        if isinstance(message_content, str):
            content = message_content
        elif isinstance(message_content, list):
            content = "".join(
                part.get("text", "")
                for part in message_content
                if isinstance(part, dict)
            ).strip()

        if not content:
            raise HTTPException(
                status_code=502,
                detail="OpenRouter returned an empty response.",
            )

        return {
            "response": content,
            "meta": {
                "model": result.get("model", DEFAULT_MODEL),
                "createdAt": datetime.now(timezone.utc).isoformat(),
                "usage": result.get("usage", {}),
            },
        }
    except HTTPException:
        raise
    except requests.exceptions.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else 502
        detail = "OpenRouter request failed."
        if exc.response is not None:
            try:
                error_payload = exc.response.json()
                detail = normalize_error_detail(error_payload)
            except ValueError:
                detail = exc.response.text or detail
        raise HTTPException(status_code=status_code, detail=detail) from exc
    except requests.exceptions.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Network error: {exc}") from exc
