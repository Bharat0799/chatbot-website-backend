# Chatbot Website Backend

FastAPI backend for a single-model OpenRouter chat app.

## Features

- Single configured model via `DEFAULT_MODEL`
- Configurable system prompt
- Short conversation history support
- Health and config endpoints

## Setup

```powershell
pip install -r requirements.txt
```

Create `backend/.env` from `.env.example`, then run:

```powershell
uvicorn main:app --host 127.0.0.1 --port 8001 --reload
```
