"""Tests for LLM provider interface and implementations.

Validates provider ABC contract and LLMResponse dataclass.
Does NOT make actual API calls.
"""
from __future__ import annotations

import pytest
from agents.llm.providers.base_provider import LLMProvider, LLMResponse


class TestLLMResponse:
    def test_dataclass_creation(self):
        resp = LLMResponse(
            text="Hello, Captain.",
            prompt_tokens=50,
            completion_tokens=10,
            model_name="test-model",
            latency_ms=123.4,
        )
        assert resp.text == "Hello, Captain."
        assert resp.prompt_tokens == 50
        assert resp.completion_tokens == 10
        assert resp.model_name == "test-model"
        assert resp.latency_ms == 123.4
        assert resp.raw_response is None

    def test_dataclass_with_raw_response(self):
        raw = {"id": "msg_123", "content": "test"}
        resp = LLMResponse(
            text="response text",
            prompt_tokens=100,
            completion_tokens=25,
            model_name="claude-test",
            latency_ms=500.0,
            raw_response=raw,
        )
        assert resp.raw_response == raw

    def test_repr_excludes_raw_response(self):
        resp = LLMResponse(
            text="test",
            prompt_tokens=1,
            completion_tokens=1,
            model_name="m",
            latency_ms=1.0,
            raw_response={"large": "payload" * 100},
        )
        repr_str = repr(resp)
        assert "payload" not in repr_str


class TestLLMProviderABC:
    def test_cannot_instantiate_abstract(self):
        with pytest.raises(TypeError, match="abstract"):
            LLMProvider()

    def test_concrete_implementation(self):
        class ConcreteProvider(LLMProvider):
            async def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
                return LLMResponse(
                    text="ok",
                    prompt_tokens=1,
                    completion_tokens=1,
                    model_name="concrete",
                    latency_ms=1.0,
                )

            def get_model_name(self) -> str:
                return "concrete"

        provider = ConcreteProvider()
        assert provider.get_model_name() == "concrete"

    def test_missing_generate_raises(self):
        with pytest.raises(TypeError):
            class IncompleteProvider(LLMProvider):
                def get_model_name(self) -> str:
                    return "incomplete"

            IncompleteProvider()

    def test_missing_get_model_name_raises(self):
        with pytest.raises(TypeError):
            class IncompleteProvider2(LLMProvider):
                async def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
                    return LLMResponse(text="", prompt_tokens=0, completion_tokens=0, model_name="", latency_ms=0)

            IncompleteProvider2()


class TestProviderImports:
    """Test that provider modules can be imported (SDK availability checked via try/except)."""

    def test_anthropic_provider_importable(self):
        from agents.llm.providers.anthropic_provider import AnthropicProvider
        assert AnthropicProvider is not None

    def test_openai_provider_importable(self):
        from agents.llm.providers.openai_provider import OpenAIProvider
        assert OpenAIProvider is not None

    def test_local_provider_importable(self):
        from agents.llm.providers.local_provider import LocalProvider
        assert LocalProvider is not None

    def test_anthropic_provider_requires_sdk(self):
        from agents.llm.providers import anthropic_provider
        if not anthropic_provider.HAS_ANTHROPIC:
            with pytest.raises(ImportError, match="anthropic"):
                from agents.llm.providers.anthropic_provider import AnthropicProvider
                AnthropicProvider()

    def test_openai_provider_requires_sdk(self):
        from agents.llm.providers import openai_provider
        if not openai_provider.HAS_OPENAI:
            with pytest.raises(ImportError, match="openai"):
                from agents.llm.providers.openai_provider import OpenAIProvider
                OpenAIProvider()

    def test_local_provider_requires_openai_sdk(self):
        from agents.llm.providers import local_provider
        if not local_provider.HAS_OPENAI:
            with pytest.raises(ImportError, match="openai"):
                from agents.llm.providers.local_provider import LocalProvider
                LocalProvider()
