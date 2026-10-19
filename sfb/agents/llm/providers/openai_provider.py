"""OpenAI provider for SFB LLM agents."""
from __future__ import annotations

import os
import time

from agents.llm.providers.base_provider import LLMProvider, LLMResponse

try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


class OpenAIProvider(LLMProvider):
    """LLM provider using OpenAI's API."""

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
        max_tokens: int = 1024,
    ) -> None:
        self._model = model
        self._max_tokens = max_tokens

        if not HAS_OPENAI:
            raise ImportError(
                "openai package is required. Install with: pip install openai"
            )

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._client = openai.OpenAI(api_key=resolved_key)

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

        return LLMResponse(
            text=choice.message.content,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            model_name=self._model,
            latency_ms=latency_ms,
            raw_response=response,
        )

    def get_model_name(self) -> str:
        return self._model
