"""Load-bearing tests: the RAG retriever actually grounds the LLM Captain.

Mirrors the spirit of tests/test_orchestrator/test_specialist_briefing.py —
toggling the conduit (here, the retriever) ON vs OFF must produce a
measurably different result. If WITH a retriever the retrieved rule text
does not reach the Captain's prompt and the section codes do not reach the
brief's rulebook_citations, then the "Constitutional Verifier" wiring is
decorative and the Captain is reasoning closed-book.

Hermetic: no network, no LM Studio, no big index.
  - The LLM client is a capturing fake that records the user prompt and
    returns a canned JSON brief.
  - Retrieval uses a real sfb.rag.Retriever over a tiny in-memory
    VectorStore seeded with ONE known rule chunk, plus a pure-Python fake
    retriever (no sentence-transformers required for the core assertions).
"""
from __future__ import annotations

from dataclasses import dataclass

import pytest
from sfb.bridge_crew.llm_captain import LLMCaptain, build_captain_retriever
from sfb.llm_client.lm_studio import LMStudioConfig, LMStudioResponse
from sfb.strategist import MatchupContext

# A unique sentinel that cannot appear in the base prompt by accident.
_RULE_TEXT = "PHOTON-OVERLOAD-SENTINEL-XYZZY photons may only overload at range 8 or less"
_RULE_CODE = "E3.42"


def _ctx() -> MatchupContext:
    return MatchupContext(
        own_ship="federation/CA",
        opponent_ship="klingon/D7",
        current_turn=1,
        max_turns=8,
        scenario_type="kill",
        initial_range=15.0,
    )


@dataclass
class _Canned:
    """Minimal SearchResult-shaped object for the fake retriever."""
    text: str
    source: str = "rules"
    score: float = 0.99
    metadata: dict | None = None


class _FakeRetriever:
    """Duck-typed retriever: search_rules + format_for_prompt only.

    Returns a fixed known rule chunk for any query, so the test never
    touches sentence-transformers or a real index.
    """

    def __init__(self, text: str = _RULE_TEXT, code: str = _RULE_CODE):
        self._results = [_Canned(text=text, metadata={"code": code})]

    def search_rules(self, query: str, top_k: int = 5):  # noqa: ARG002
        return list(self._results)

    def format_for_prompt(self, results) -> str:
        return "\n".join(f"[rules:{r.metadata['code']}] {r.text}" for r in results)


class _CapturingClient:
    """Fake LMStudioClient that records the last user prompt it saw."""

    def __init__(self):
        self.config = LMStudioConfig(base_url="http://localhost:1234/v1")
        self.last_user_prompt: str | None = None

    def chat(self, *, system=None, user=None, **kwargs) -> LMStudioResponse:  # noqa: ARG002
        self.last_user_prompt = user
        # Canned valid brief JSON (no rulebook_citations of its own, so any
        # citations on the final brief must come from the retriever).
        content = (
            '{"target_range": 8, "target_shield": 1, '
            '"weapons_engagement": "photon_overload", "fire_impulse": 16}'
        )
        return LMStudioResponse(
            content=content,
            prompt_tokens=10,
            completion_tokens=10,
            finish_reason="stop",
            raw={},
        )


class TestLLMCaptainRAGGrounding:
    def test_no_retriever_is_closed_book(self):
        client = _CapturingClient()
        captain = LLMCaptain(client=client)  # retriever defaults to None
        brief = captain.propose_initial_brief(_ctx())

        # The retrieved rule text is NOT in the prompt (closed-book).
        assert _RULE_TEXT not in (client.last_user_prompt or "")
        # No retrieval → no rule-derived citations on the brief.
        assert _RULE_CODE not in brief.rulebook_citations

    def test_retriever_injects_rules_into_prompt(self):
        client = _CapturingClient()
        captain = LLMCaptain(client=client, retriever=_FakeRetriever())
        captain.propose_initial_brief(_ctx())

        # The retrieved rule text MUST reach the Captain's prompt.
        assert client.last_user_prompt is not None
        assert _RULE_TEXT in client.last_user_prompt

    def test_retriever_surfaces_citations_on_brief(self):
        client = _CapturingClient()
        captain = LLMCaptain(client=client, retriever=_FakeRetriever())
        brief = captain.propose_initial_brief(_ctx())

        # The retrieved section code MUST land in rulebook_citations even
        # though the LLM's canned JSON didn't include it.
        assert _RULE_CODE in brief.rulebook_citations

    def test_retriever_changes_prompt_vs_no_retriever(self):
        """The load-bearing toggle: ON vs OFF prompts must differ."""
        off_client = _CapturingClient()
        LLMCaptain(client=off_client).propose_initial_brief(_ctx())

        on_client = _CapturingClient()
        LLMCaptain(client=on_client, retriever=_FakeRetriever()).propose_initial_brief(_ctx())

        assert off_client.last_user_prompt != on_client.last_user_prompt

    def test_broken_retriever_falls_back_to_closed_book(self):
        """A retriever that raises must not break the Captain."""

        class _BoomRetriever:
            def search_rules(self, query, top_k=5):  # noqa: ARG002
                raise RuntimeError("index missing")

            def format_for_prompt(self, results):  # noqa: ARG002
                return ""

        client = _CapturingClient()
        captain = LLMCaptain(client=client, retriever=_BoomRetriever())
        brief = captain.propose_initial_brief(_ctx())  # must not raise

        assert _RULE_TEXT not in (client.last_user_prompt or "")
        assert brief is not None


class TestLLMCaptainRAGWithRealStore:
    """Same proof but driven through a real sfb.rag.Retriever over a tiny
    in-memory VectorStore — exercises the actual production retrieval path.
    Skips cleanly if sentence-transformers / numpy aren't installed.
    """

    def test_real_retriever_grounds_captain(self):
        st = pytest.importorskip("sentence_transformers")  # noqa: F841
        from sfb.rag import Embedder, Retriever, VectorStore
        from sfb.rag.indexer import SOURCE_RULES

        embedder = Embedder()
        store = VectorStore(":memory:", dim=embedder.dim)
        store.add(
            id="rule-1",
            vector=embedder.encode(_RULE_TEXT, normalize=True),
            text=_RULE_TEXT,
            source=SOURCE_RULES,
            metadata={"code": _RULE_CODE},
        )
        retriever = Retriever(store=store, embedder=embedder)

        client = _CapturingClient()
        captain = LLMCaptain(client=client, retriever=retriever)
        brief = captain.propose_initial_brief(_ctx())

        assert _RULE_TEXT in (client.last_user_prompt or "")
        assert _RULE_CODE in brief.rulebook_citations


class TestBuildCaptainRetriever:
    def test_missing_index_returns_none(self):
        # A path that does not exist must degrade to None, not raise.
        retriever = build_captain_retriever("/nonexistent/path/to/sfb_index.db")
        assert retriever is None

    def test_none_retriever_keeps_captain_closed_book(self):
        client = _CapturingClient()
        captain = LLMCaptain(
            client=client,
            retriever=build_captain_retriever("/nonexistent/index.db"),
        )
        brief = captain.propose_initial_brief(_ctx())
        assert brief is not None
        assert _RULE_CODE not in brief.rulebook_citations
