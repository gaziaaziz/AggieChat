"""
Single entry point for every LLM generation call in AggieChat.

Backend is chosen by LLM_BACKEND (config.py / environment):
  "tamu"   -> ChatOpenAI pointed at the TAMU endpoint (default)
  "ollama" -> ChatOllama against the local Ollama server

Embeddings are NOT handled here; they stay on Ollama (OLLAMA_URL in config.py).

Usage:
    from llm import llm
    text = llm.chat(messages, temperature=0.0)
    for token in llm.stream(messages, temperature=0.1):
        ...
"""
from __future__ import annotations

import os
from typing import Iterator

from config import (
    LLM_BACKEND,
    LLM_MODEL,
    LLM_TIMEOUT,
    MAX_TOKENS,
    OLLAMA_HOST,
    TAMU_BASE_URL,
    TAMU_MODEL,
)

from dotenv import load_dotenv

load_dotenv()


class LLM:
    def __init__(
        self,
        backend: str = LLM_BACKEND,
        ollama_model: str = LLM_MODEL,
        ollama_host: str = OLLAMA_HOST,
        tamu_model: str = TAMU_MODEL,
        tamu_base_url: str = TAMU_BASE_URL,
        max_tokens: int = MAX_TOKENS,
        default_timeout: int = LLM_TIMEOUT,
    ):
        if backend not in ("tamu", "ollama"):
            raise ValueError(f"Unknown LLM_BACKEND {backend!r}; use 'tamu' or 'ollama'.")
        print("="*20, f"Using {backend} backend for LLM.", "="*20, sep=" ")
        self.backend         = backend
        self.ollama_model    = ollama_model
        self.ollama_host     = ollama_host
        self.tamu_model      = tamu_model
        self.tamu_base_url   = tamu_base_url
        self.max_tokens      = max_tokens
        self.default_timeout = default_timeout
        self._clients: dict[tuple, object] = {}

    # CLIENTS

    def client(self, temperature: float = 0.0, timeout: int | None = None):
        """Return a cached LangChain chat model for these settings."""
        timeout = self.default_timeout if timeout is None else timeout
        key = (round(temperature, 3), timeout)
        if key not in self._clients:
            self._clients[key] = self._build(temperature, timeout)
        return self._clients[key]

    def _build(self, temperature: float, timeout: int):
        if self.backend == "ollama":
            # Imported lazily so TAMU-only installs don't need langchain-ollama.
            from langchain_ollama import ChatOllama
            return ChatOllama(
                model=self.ollama_model,
                base_url=self.ollama_host,
                temperature=temperature,
                client_kwargs={"timeout": timeout},
            )

        # Default: TAMU via OpenAI-compatible API. Imported lazily for the same reason.
        # The TAMU model only accepts its default temperature (1), so `temperature`
        # is deliberately not sent. The endpoint also answers in SSE even for
        # non-streaming requests, so chat() collects the stream instead of invoke().
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=self.tamu_model,
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=self.tamu_base_url,
            max_tokens=self.max_tokens,
            timeout=timeout,
        )

    # GENERATION

    def chat(self, messages: list[dict], temperature: float = 0.0,
             timeout: int | None = None) -> str:
        """One generation; returns the full reply text."""
        if self.backend == "tamu":
            return "".join(self.stream(messages, temperature, timeout))
        result = self.client(temperature, timeout).invoke(messages)
        return _content_to_str(result.content)

    def stream(self, messages: list[dict], temperature: float = 0.1,
               timeout: int | None = None) -> Iterator[str]:
        """Yield reply text chunks as they are generated."""
        for chunk in self.client(temperature, timeout).stream(messages):
            text = _content_to_str(chunk.content)
            if text:
                yield text


def _content_to_str(content) -> str:
    # Most providers return str; some return a list of content blocks.
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in content
        )
    return str(content or "")


# Shared instance configured from config.py / LLM_BACKEND.
llm = LLM()
