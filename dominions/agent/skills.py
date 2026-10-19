#!/usr/bin/env python3
"""Skills: retrieval-backed knowledge modules a decider reasons over
(`documents/ml-architecture-plan.md` section 3, phase P1).

Plain-English intent: a decider should be able to ask a rules question -- "how
does site search work?", "what happens when I storm a castle?" -- and get back
cited passages (which manual, which page, which heading), never an uncited
paraphrase. Today the corpus is the Illwinter manuals already indexed by
`documents/rag.py` (FTS5, BM25-ranked); phase P2's strategy corpus extends the
SAME index rather than replacing it, so this interface does not change then.

Isolation: a skill reads a rulebook, never a game. Nothing here opens a save,
a dump, or an env, so a skill answer cannot carry god-view by construction.

Fail-loud: no index means `SkillIndexMissing`, not an empty answer -- a decider
that silently "knows nothing" would degrade a run without anyone noticing.
The index file itself is gitignored (Illwinter copyright, see `rag.py`);
`python3 documents/rag.py build` creates it from the manuals.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

#: The FTS5 index `documents/rag.py build` writes (same path it uses).
INDEX = Path(__file__).resolve().parents[1] / "documents" / "dom6manuals.index.sqlite3"


class SkillIndexMissing(FileNotFoundError):
    """No rules index at the given path. Build it with `documents/rag.py build`."""


class NoSearchableTerms(ValueError):
    """The question had no word FTS5 could search for."""


@dataclass(frozen=True)
class Passage:
    """One cited hit: which manual (`doc`), which page, the nearest heading, the
    matched text, and its BM25 rank score (higher is better)."""

    doc: str
    page: int
    heading: str
    text: str
    score: float

    @property
    def cite(self) -> str:
        head = f" — {self.heading}" if self.heading else ""
        return f"[{self.doc}] p.{self.page}{head}"

    def cited(self) -> str:
        """The passage as one string a decider can read: citation, then text.
        This is what goes into `TurnContext.skills`."""
        return f"{self.cite}: {' '.join(self.text.split())}"


def _fts_query(question: str) -> str:
    """Quote every term so punctuation cannot become FTS5 syntax (the same rule
    `documents/rag.py::_fts_query` applies; that one `sys.exit`s on an empty
    query because it is a CLI, this one raises)."""
    terms = [t for t in re.findall(r"[A-Za-z0-9#'\-]+", question) if len(t) > 1]
    if not terms:
        raise NoSearchableTerms(f"no searchable terms in: {question!r}")
    return " OR ".join(f'"{t}"' for t in terms)


class SkillLibrary:
    """Cited retrieval over the rules index. `retrieve(question)` is the whole
    interface a decider needs; `ask(name)` runs one of the named `SKILLS`."""

    def __init__(self, index_path: Path = INDEX):
        self.index_path = Path(index_path)

    def retrieve(self, question: str, limit: int = 6) -> list[Passage]:
        if not self.index_path.exists():
            raise SkillIndexMissing(
                f"no rules index at {self.index_path} -- run: python3 documents/rag.py build")
        query = _fts_query(question)
        con = sqlite3.connect(str(self.index_path))
        try:
            rows = con.execute(
                "SELECT doc, page, heading, body, bm25(chunks, 1.0, 2.0)"
                " FROM chunks WHERE chunks MATCH ? ORDER BY bm25(chunks, 1.0, 2.0) LIMIT ?",
                (query, limit),
            ).fetchall()
        finally:
            con.close()
        # bm25() returns a NEGATIVE rank (lower = better); flip so higher is better.
        return [Passage(doc=d, page=int(p), heading=h or "", text=b, score=-s)
                for d, p, h, b, s in rows]

    def ask(self, name: str, limit: int = 6) -> list[Passage]:
        if name not in SKILLS:
            raise KeyError(f"unknown skill {name!r} (known: {sorted(SKILLS)})")
        return self.retrieve(SKILLS[name], limit)


#: Named skills = fixed questions over the corpus, one per knowledge area a lane
#: draws on (plan section 4's "skill focus" column). Phase P2 adds the
#: strategy-corpus skills ("Ulm early-game build order") beside these.
#: Phrased as QUESTIONS, not keyword bags: BM25 tokenises either the same way, and the hybrid
#: library's embedder and reranker both read a question far better than a word list.
#: `thrones` was added 2026-09-04 -- the `ascend` route had no doctrine to read, and a throne
#: game is not a bigger expansion game.
SKILLS: dict[str, str] = {
    "site_search": "How do I search for magic sites, and which spells search remotely?",
    "siege_storm": "How does besieging a fortress work, and when should I storm the walls?",
    "dominion_preach": "How does dominion spread, and when is preaching or a temple worth it?",
    "recruitment": "What should I recruit early, and how do gold, resources and upkeep limit it?",
    "research": "How should I choose a research path and how are research points earned?",
    "province_defence": "How much province defence is worth buying, and what does it stop?",
    "thrones": "How does a throne game work, and how do I claim ascension points safely?",
    "expansion": "How should I plan my early expansion, and which independents do I take first?",
}


def _retrieval_module():
    """`documents/retrieval.py` loaded by path: `documents/` sits beside this package but is
    not itself importable (it holds DVC artifacts and CLIs, not library code)."""
    import importlib.util  # noqa: PLC0415 -- optional, heavy

    path = Path(__file__).resolve().parents[1] / "documents" / "retrieval.py"
    if not path.exists():
        raise SkillIndexMissing(f"no retrieval module at {path}")
    import sys  # noqa: PLC0415

    name = "dominions_retrieval"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # REGISTERED BEFORE EXEC: a dataclass in the module resolves its annotations through
    # `sys.modules[cls.__module__]`, and an unregistered module makes that `None`.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class HybridLibrary:
    """`SkillLibrary`'s interface over `documents/retrieval.py`: BM25 and vector search fused,
    then reranked by a cross-encoder that reads the question and the passage together.

    Prefer this for strategy questions. Keyword search finds the WORD "expansion"; it does not
    find the IDEA of an early-game expansion plan, and measured 2026-09-04 it answered that
    question with a page about a water spell.

    `nation` narrows to that nation's guides plus the general ones -- the corpus records which
    nation each guide is about, and an Ulm question should not be answered from a Pythium
    guide. Fails loud exactly as `SkillLibrary` does: no index, or an index carrying no
    vectors, raises rather than quietly degrading to keyword-only.
    """

    def __init__(self, index: Path | None = None, rerank: bool = True):
        retrieval = _retrieval_module()
        self.retriever = retrieval.Retriever(
            index or retrieval.INDEX, rerank_model=retrieval.RERANK_MODEL if rerank else None)

    @property
    def index_path(self) -> Path:
        return self.retriever.index

    def retrieve(self, question: str, limit: int = 6, *, nation: str | None = None,
                 kind: str | None = None) -> list:
        return self.retriever.search(question, limit=limit, nation=nation, kind=kind)

    def ask(self, name: str, limit: int = 6, *, nation: str | None = None,
            kind: str | None = None) -> list:
        if name not in SKILLS:
            raise KeyError(f"unknown skill {name!r} (known: {sorted(SKILLS)})")
        return self.retrieve(SKILLS[name], limit, nation=nation, kind=kind)
