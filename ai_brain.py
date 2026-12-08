import os
import requests

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"


def _load_groq_api_key() -> str:
    try:
        import streamlit as st

        if "GROQ_API_KEY" in st.secrets:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass

    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        from config import GROQ_API_KEY

        return str(GROQ_API_KEY or "").strip()
    except Exception:
        return ""


def get_ai_decision(prompt: str, model: str = DEFAULT_MODEL) -> str:
    api_key = _load_groq_api_key()
    if not api_key or api_key == "your_groq_api_key":
        return "CAUTION (Missing GROQ_API_KEY)"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 300,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Respond with ONLY ONE short sentence (max 14 words) starting with "
                    "CONFIRM, CAUTION, or SKIP. No multi-sentence analysis."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }

    resp = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    msg = data["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    if not text and msg.get("reasoning"):
        lines = [ln.strip() for ln in str(msg["reasoning"]).splitlines() if ln.strip()]
        text = lines[-1] if lines else "CAUTION"
    first_line = text.splitlines()[0].strip() if text else "CAUTION"
    return first_line[:120]
