"""Abstract base for LLM providers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMResponse:
    """Response from an LLM provider."""
    text: str
    prompt_tokens: int
    completion_tokens: int
    model_name: str
    latency_ms: float
    raw_response: Any = field(default=None, repr=False)


class LLMProvider(ABC):
    """Abstract interface for LLM API providers."""

    @abstractmethod
    async def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        """Generate a completion from the LLM.

        Args:
            prompt: The user/action prompt.
            system_prompt: Optional system prompt for context.

        Returns:
            LLMResponse with text, token counts, and metadata.
        """
        ...

    @abstractmethod
    def get_model_name(self) -> str:
        """Return the model identifier string."""
        ...
