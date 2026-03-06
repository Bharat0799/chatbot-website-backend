from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import os
from pathlib import Path
import requests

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

class Message(BaseModel):
    message: str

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

@app.post("/chat")
async def chat(data: Message):
    if not OPENROUTER_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="OPENROUTER_API_KEY is not configured. Add it to backend/.env.",
        )

    if not data.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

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
                "messages": [
                    {"role": "system", "content": "You are a helpful AI assistant."},
                    {"role": "user", "content": data.message},
                ],
            },
        )

        result = response.json()
        content = (
            result.get("choices", [{}])[0]
            .get("message", {})
            .get("content")
        )

        if not content:
            raise HTTPException(
                status_code=502,
                detail="OpenRouter returned an empty response.",
            )

        return {"response": content}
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
