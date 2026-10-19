"""LLM agent framework for SFB AI Arena.

Provides LLM-powered captains that use bridge reports and structured prompts
to make tactical decisions via API providers (Anthropic, OpenAI, local models).
"""
from agents.llm.llm_agent import LLMAgent
from agents.llm.response_parser import LLMResponseError

__all__ = ["LLMAgent", "LLMResponseError"]
