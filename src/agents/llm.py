import logging
import os
import time
import uuid

import pandas as pd
import requests

from src.config import (
    GROQ_MAX_TOKENS,
    GROQ_MODELS,
    GROQ_TEMPERATURE,
    GROQ_TIMEOUT,
    GROQ_URL,
    MAX_LOG_CHARS,
)

log = logging.getLogger(__name__)


def _generate(model, prompt, api_key):
    response = requests.post(
        GROQ_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": GROQ_TEMPERATURE,
            "max_completion_tokens": GROQ_MAX_TOKENS,
            "reasoning_effort": "low",
        },
        timeout=GROQ_TIMEOUT,
    )
    response.raise_for_status()
    choice = response.json()["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("completion truncated at the token limit")
    text = (choice["message"]["content"] or "").strip()
    if not text:
        raise ValueError("empty completion")
    return text


def call_llm_with_logging(agent_name, prompt, fallback_fn, alert_signature=""):
    logs = []

    def record(model, status, response="", latency_ms=0.0, error=""):
        logs.append(
            {
                "call_id": str(uuid.uuid4()),
                "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "agent_name": agent_name,
                "model_name": model,
                "alert_signature": alert_signature,
                "prompt": prompt[:MAX_LOG_CHARS],
                "response": response[:MAX_LOG_CHARS],
                "latency_ms": latency_ms,
                "status": status,
                "error_message": error[:500],
            }
        )

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    for model in GROQ_MODELS if api_key else ():
        started = time.monotonic()
        try:
            text = _generate(model, prompt, api_key)
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
            log.warning("%s failed for %s: %s", model, agent_name, type(exc).__name__)
            error = str(exc).replace(api_key, "[redacted]") or type(exc).__name__
            record(model, "failed", latency_ms=(time.monotonic() - started) * 1000, error=error)
            continue
        record(model, "success", text, (time.monotonic() - started) * 1000)
        return text, logs

    text = fallback_fn()
    record("template_fallback", "fallback", text)
    return text, logs
