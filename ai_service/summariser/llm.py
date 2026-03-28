"""
LLM-based structured summariser.

Supports:
  - SambaNova (Meta-Llama-3.1-405B / DeepSeek-R1) via OpenAI-compatible SDK — PRIMARY
  - OpenAI (gpt-4o, gpt-4o-mini) via openai SDK — secondary
  - Ollama (mistral, llama3, etc.) via httpx local endpoint — tertiary
  - Graceful fallback to extractive summary if all LLMs unavailable

Output is a structured JSON dict with keys:
  overview, pros, cons, key_clauses
"""

from __future__ import annotations

import json
import textwrap
import time

from app.core.config import get_settings
from app.core.logging import get_logger

settings = get_settings()
logger = get_logger(__name__)

# ── Prompt template ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
You are a legal policy analyst. You will be given a policy document or set of clauses.
Your task is to produce a structured JSON summary with this exact schema:
{
  "overview": "<one clear paragraph summarising the policy in plain English>",
  "pros": ["<advantage 1>", "<advantage 2>", ...],
  "cons": ["<risk or disadvantage 1>", "<risk or disadvantage 2>", ...],
  "key_clauses": [
    {"order_index": <int>, "text": "<first 200 chars>", "reason": "<why this clause matters>"},
    ...
  ]
}
Rules:
- pros and cons must each have 3–7 bullet points
- key_clauses must list the 3–5 most important clauses
- Return ONLY valid JSON. No markdown fences, no extra text.
- Be concise and precise. Avoid legal jargon where possible.
""").strip()


def _user_message(clauses: list[dict]) -> str:
    clause_text = "\n\n".join(
        f"[Clause {c['order_index']}] {c['text'][:600]}" for c in clauses[:60]
    )
    return f"Policy clauses:\n\n{clause_text}"


def _parse_llm_response(raw: str) -> dict:
    """Robustly parse the JSON response, stripping markdown fences if present."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw)


# ── SambaNova backend (OpenAI-compatible) ─────────────────────────────────────

def _call_sambanova(clauses: list[dict], model: str) -> dict:
    """
    Call SambaNova's OpenAI-compatible API.
    Base URL: https://api.sambanova.ai/v1
    Supported hero models (March 2026):
      - Meta-Llama-3.1-405B-Instruct  (flagship, 16-bit, best accuracy)
      - DeepSeek-R1                    (chain-of-thought, math, logic)
      - Meta-Llama-3.3-70B-Instruct   (fast, good for summarisation)
    """
    import openai

    client = openai.OpenAI(
        api_key=settings.SAMBANOVA_API_KEY,
        base_url=settings.SAMBANOVA_BASE_URL,
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": _user_message(clauses)},
        ],
        temperature=0.1,
        top_p=0.1,
        max_tokens=1500,
    )
    raw = response.choices[0].message.content
    tokens = getattr(response.usage, "total_tokens", "?")
    logger.info("sambanova_response_received", model=model, tokens=tokens)
    return _parse_llm_response(raw)


# ── OpenAI backend ────────────────────────────────────────────────────────────

def _call_openai(clauses: list[dict], model: str) -> dict:
    import openai
    client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": _user_message(clauses)},
        ],
        temperature=0.2,
        max_tokens=1500,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content
    logger.info("llm_response_received", model=model, tokens=response.usage.total_tokens)
    return _parse_llm_response(raw)


# ── Ollama backend ────────────────────────────────────────────────────────────

def _call_ollama(clauses: list[dict], model: str) -> dict:
    import httpx

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": _user_message(clauses)},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2, "num_predict": 1500},
    }

    response = httpx.post(
        f"{settings.OLLAMA_BASE_URL}/api/chat",
        json=payload,
        timeout=120.0,
    )
    response.raise_for_status()
    raw = response.json()["message"]["content"]
    logger.info("ollama_response_received", model=model)
    return _parse_llm_response(raw)


# ── Public API ────────────────────────────────────────────────────────────────

def llm_summarise(
    clauses: list[dict],
    model: str | None = None,
) -> dict | None:
    """
    Attempt LLM summarisation.

    Priority order:
      1. SambaNova (if SAMBANOVA_API_KEY is set) — free, 405B Llama, no quantization
      2. OpenAI    (if OPENAI_API_KEY is set)
      3. Ollama    (local fallback)
      4. None      → caller uses extractive summariser

    Args:
        clauses:  List of {order_index, text} dicts
        model:    Override model name (else uses settings.SAMBANOVA_MODEL)
    """
    # ── 1. SambaNova (priority) ────────────────────────────────────────────────
    if settings.SAMBANOVA_API_KEY:
        sn_model = model or settings.SAMBANOVA_MODEL
        try:
            return _call_sambanova(clauses, sn_model)
        except Exception as exc:
            logger.warning("sambanova_summarise_failed", error=str(exc), model=sn_model)
            # Respect rate-limit: auto-retry once after 2s
            if "429" in str(exc):
                time.sleep(2)
                try:
                    return _call_sambanova(clauses, sn_model)
                except Exception as exc2:
                    logger.warning("sambanova_retry_failed", error=str(exc2))

    # ── 2. OpenAI ─────────────────────────────────────────────────────────────
    if settings.OPENAI_API_KEY:
        oa_model = model or settings.SUMMARY_MODEL
        try:
            return _call_openai(clauses, oa_model)
        except Exception as exc:
            logger.warning("openai_summarise_failed", error=str(exc), model=oa_model)

    # ── 3. Ollama ─────────────────────────────────────────────────────────────
    ollama_model = settings.OLLAMA_MODEL
    try:
        return _call_ollama(clauses, ollama_model)
    except Exception as exc:
        logger.warning("ollama_summarise_failed", error=str(exc), model=ollama_model)

    return None
