"""Shared helper for posting prompts to the Gemma 4 26B summarizer endpoint.

Used by:
- `tools/web.py`'s `_summarize_content` (extract-from-page summarization)
- `agent._summarize_for_history` (compact tool-result summaries for history)

Both paths use the same long-context model. Interactive extraction uses a
shorter timeout because the agent can still use the raw source on failure.

History summarization (`agent._summarize_for_history`) passes its own
`systemInstruction` — takeaways-only, no echo of user/tool metadata — while
`fetch_url` uses an extraction-oriented instruction.

This module is dependency-light (only `httpx` + stdlib) and does a blocking
HTTP call. Call from async contexts via `asyncio.to_thread(summarize_gemma, ...)`.
"""
from __future__ import annotations

import time

import httpx

from config import GEMINI_API_KEY_FREE_RESOLVED

MODEL = "gemma-4-26b-a4b-it"
_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

_HTTP_TIMEOUT_S = 60
_RETRIES = 3
_EXTRACTION_READ_TIMEOUT_S = 8


def summarize_gemma(
    system_instruction: str,
    user_prompt: str,
    max_output_tokens: int = 8192,
) -> str:
    """Blocking call to Gemma 26B. Returns the concatenated non-thought text
    from the first candidate. Retries on 429 with exponential backoff.

    Raises `RuntimeError` if every retry fails or the API returns no candidates.
    """
    return _generate(system_instruction, user_prompt, max_output_tokens, _HTTP_TIMEOUT_S, _RETRIES)


def extract_with_gemma(system_instruction: str, user_prompt: str) -> str:
    """Try interactive extraction once. The caller can fall back to raw source text."""
    text = _generate(system_instruction, user_prompt, 8192, _EXTRACTION_READ_TIMEOUT_S, 1)
    if not text:
        raise RuntimeError("summarizer: no visible extraction")
    return text


def _generate(
    system_instruction: str, user_prompt: str, max_output_tokens: int, timeout_s: int, attempts: int,
) -> str:
    payload = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"maxOutputTokens": max_output_tokens},
    }

    with httpx.Client(timeout=timeout_s) as client:
        for attempt in range(attempts):
            resp = client.post(_URL, headers={"x-goog-api-key": GEMINI_API_KEY_FREE_RESOLVED}, json=payload)
            if resp.status_code == 429 and attempt < attempts - 1:
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            candidates = resp.json().get("candidates", [])
            if not candidates:
                raise RuntimeError("summarizer: no candidates in response")
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(
                p["text"] for p in parts
                if "text" in p and not p.get("thought")
            )
            return text.strip()

    raise RuntimeError("summarizer: all retries exhausted")
