"""Anthropic Claude provider for SFB LLM agents."""
from __future__ import annotations

import os
import time

from agents.llm.providers.base_provider import LLMProvider, LLMResponse

try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False


class AnthropicProvider(LLMProvider):
    """LLM provider using Anthropic's Claude API."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: str | None = None,
        max_tokens: int = 1024,
    ) -> None:
        self._model = model
        self._max_tokens = max_tokens

        if not HAS_ANTHROPIC:
            raise ImportError(
                "anthropic package is required. Install with: pip install anthropic"
            )

        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self._client = anthropic.Anthropic(api_key=resolved_key)

    async def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        start = time.monotonic()

        kwargs: dict = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = self._client.messages.create(**kwargs)

        latency_ms = (time.monotonic() - start) * 1000

        return LLMResponse(
            text=response.content[0].text,
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
            model_name=self._model,
            latency_ms=latency_ms,
            raw_response=response,
        )

    def get_model_name(self) -> str:
        return self._model
