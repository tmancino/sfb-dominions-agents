"""Local model provider for SFB LLM agents (vLLM, Ollama, etc).

Uses OpenAI-compatible API endpoints for local model inference.
"""
from __future__ import annotations

import time

from agents.llm.providers.base_provider import LLMProvider, LLMResponse

try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


class LocalProvider(LLMProvider):
    """LLM provider for local models via OpenAI-compatible API."""

    def __init__(
        self,
        model: str = "local-model",
        endpoint: str = "http://localhost:8000/v1",
        max_tokens: int = 1024,
    ) -> None:
        self._model = model
        self._endpoint = endpoint
        self._max_tokens = max_tokens

        if not HAS_OPENAI:
            raise ImportError(
                "openai package is required for local provider. "
                "Install with: pip install openai"
            )

        self._client = openai.OpenAI(
            api_key="not-needed",
            base_url=endpoint,
        )

    async def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        start = time.monotonic()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            max_tokens=self._max_tokens,
        )

        latency_ms = (time.monotonic() - start) * 1000

        choice = response.choices[0]
        usage = response.usage

        return LLMResponse(
            text=choice.message.content,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            model_name=self._model,
            latency_ms=latency_ms,
            raw_response=response,
        )

    def get_model_name(self) -> str:
        return self._model
