# -*- coding: utf-8 -*-
"""
llm.py – tiny provider-agnostic chat client (plain HTTP, no SDKs).

Pick the provider by setting ONE of these (env vars or Streamlit secrets):
  ANTHROPIC_API_KEY   -> Claude          (default model: claude-haiku-5-5)
  OPENAI_API_KEY      -> OpenAI          (default model: gpt-4o-mini)
  GEMINI_API_KEY      -> Google Gemini   (default model: gemini-2.0-flash)
  GROQ_API_KEY        -> Groq            (default model: llama-3.3-70b-versatile)
  OPENROUTER_API_KEY  -> OpenRouter      (default model: openai/gpt-4o-mini)
  LLM_API_KEY + LLM_BASE_URL -> any OpenAI-compatible endpoint
Optional: LLM_PROVIDER (force one), LLM_MODEL (override the model name).
Default model names are guesses that may be outdated – set LLM_MODEL if a call fails.
"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Optional

import requests

TIMEOUT = 45

DEFAULTS = {
    "anthropic":  {"model": "claude-haiku-5-5",           "key": "ANTHROPIC_API_KEY"},
    "openai":     {"model": "gpt-4o-mini",                "key": "OPENAI_API_KEY",     "base": "https://api.openai.com/v1"},
    "gemini":     {"model": "gemini-2.0-flash",           "key": "GEMINI_API_KEY"},
    "groq":       {"model": "llama-3.3-70b-versatile",    "key": "GROQ_API_KEY",       "base": "https://api.groq.com/openai/v1"},
    "openrouter": {"model": "openai/gpt-4o-mini",         "key": "OPENROUTER_API_KEY", "base": "https://openrouter.ai/api/v1"},
    "custom":     {"model": "gpt-4o-mini",                "key": "LLM_API_KEY"},
}
ORDER = ["anthropic", "openai", "gemini", "groq", "openrouter", "custom"]


class LLMError(Exception):
    pass


class LLMClient:
    def __init__(self, provider: str, api_key: str, model: str, base_url: Optional[str] = None):
        self.provider, self.api_key, self.model, self.base_url = provider, api_key, model, base_url

    @property
    def label(self) -> str:
        return f"{self.provider} · {self.model}"

    # ------------------------------------------------------------------
    def chat(self, system: str, messages: List[Dict[str, str]],
             max_tokens: int = 700, temperature: float = 0.3) -> str:
        """messages: [{'role': 'user'|'assistant', 'content': str}, ...]"""
        for attempt in range(2):
            try:
                if self.provider == "anthropic":
                    r = self._anthropic(system, messages, max_tokens, temperature)
                elif self.provider == "gemini":
                    r = self._gemini(system, messages, max_tokens, temperature)
                else:
                    r = self._openai_compat(system, messages, max_tokens, temperature)
            except requests.RequestException as e:
                if attempt == 0:
                    time.sleep(1.5); continue
                raise LLMError(f"network error: {e}") from e
            if r.status_code in (429, 500, 502, 503, 529) and attempt == 0:
                time.sleep(2); continue
            if r.status_code >= 400:
                raise LLMError(f"{self.provider} HTTP {r.status_code}: {r.text[:300]}")
            return self._parse(r.json())
        raise LLMError("unreachable")

    # ---- provider specific -------------------------------------------
    def _anthropic(self, system, messages, max_tokens, temperature):
        return requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                  "system": system, "messages": messages}, timeout=TIMEOUT)

    def _openai_compat(self, system, messages, max_tokens, temperature):
        base = (self.base_url or "https://api.openai.com/v1").rstrip("/")
        return requests.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "content-type": "application/json"},
            json={"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                  "messages": [{"role": "system", "content": system}] + messages}, timeout=TIMEOUT)

    def _gemini(self, system, messages, max_tokens, temperature):
        contents = [{"role": "model" if m["role"] == "assistant" else "user",
                     "parts": [{"text": m["content"]}]} for m in messages]
        return requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            headers={"x-goog-api-key": self.api_key, "content-type": "application/json"},
            json={"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
                  "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}},
            timeout=TIMEOUT)

    def _parse(self, data: dict) -> str:
        try:
            if self.provider == "anthropic":
                text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
            elif self.provider == "gemini":
                text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
            else:
                text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected response format: {str(data)[:300]}") from e
        text = (text or "").strip()
        if not text:
            raise LLMError("empty response")
        return text


# ----------------------------------------------------------------------
def get_client() -> Optional[LLMClient]:
    """Build a client from environment variables; None if no key is configured."""
    forced = os.environ.get("LLM_PROVIDER", "").strip().lower()
    candidates = [forced] if forced in DEFAULTS else ORDER
    for prov in candidates:
        d = DEFAULTS[prov]
        key = os.environ.get(d["key"], "").strip()
        if prov == "gemini" and not key:
            key = os.environ.get("GOOGLE_API_KEY", "").strip()
        if not key:
            continue
        base = os.environ.get("LLM_BASE_URL") if prov == "custom" else d.get("base")
        if prov == "custom" and not base:
            continue
        return LLMClient(prov, key, os.environ.get("LLM_MODEL", "").strip() or d["model"], base)
    return None
