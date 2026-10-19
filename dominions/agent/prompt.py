#!/usr/bin/env python3
"""The system prompt the harness gives a language model, built from what the harness IS.

WHY THIS IS GENERATED AND NOT WRITTEN DOWN
    A hand-typed prompt that says "you have a campaign planner and an attack-odds model" is
    true on the day it is written and quietly false a month later. Every lane, tracker and
    order verb here is read out of the code at call time, so a prompt can never claim a
    capability that was removed or miss one that was added. The same reason `agent/tools.py`
    derives its verbs from the env's own action space rather than a second hand-kept list.

WHAT THE MODEL IS FOR, AND WHAT IT IS NOT
    It advises the STRATEGY lane -- the general. Its output is a PLAN, never an order: it
    changes which route the empire is committed to, and the route changes what the allocator
    funds first. Orders are written by the lanes and ruled on by the gate. So a model here
    cannot smuggle anything past validation, and it cannot spend money it was not granted.

    It is also not the arithmetic. Win probabilities come from calibrated models (independents
    AUC 0.92, nation-vs-nation AUC 0.95); costs come from the game data. A model that
    estimates a fight it could have queried is guessing with extra steps.

THE THREE THINGS A PROMPT MUST CARRY
    1. **What already exists**, so the advice is "change the route to defend" and not "you
       should build a campaign planner".
    2. **What can be asked**, as tools with honest names and arguments.
    3. **What an answer must look like**, so the reply parses and passes the gate.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCTRINE = HERE.parent / "documents" / "doctrine"


@dataclass(frozen=True)
class ToolSpec:
    """One read-only thing the model may ask for. `args` is name -> what it means; keep both
    honest, because a tool whose description overstates it is worse than a missing tool."""

    name: str
    what: str
    args: dict[str, str] = field(default_factory=dict)
    returns: str = ""

    def line(self) -> str:
        args = ", ".join(f"{k}: {v}" for k, v in self.args.items())
        what = self.what.rstrip(".")
        return f"- `{self.name}({args})` — {what}." + (f" Returns {self.returns}." if self.returns else "")


#: The read-only surface. NOTHING here writes: a tool call can never become an order, which is
#: what makes it safe to let a model call them freely.
TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("doctrine.index", "list every doctrine note by section, with the question it answers",
             {}, "the index page"),
    ToolSpec("doctrine.read", "read one synthesised doctrine note",
             {"section": "strategy|military|magic|intel|pretender|nations", "topic": "note name"},
             "the note, every claim carrying its source"),
    ToolSpec("rules.search", "search the corpus directly: Illwinter's manuals, community guides, "
             "wiki pages and the generated rules pages",
             {"question": "a real question, not keywords", "nation": "optional nation tag to narrow to"},
             "cited passages, best first"),
    ToolSpec("unit.stats", "a unit's real stats and costs from the game data",
             {"name_or_id": "unit name or type id"}, "the engine's own numbers"),
    ToolSpec("nation.roster", "what a nation can recruit, with costs",
             {"nation": "nation tag, e.g. ma_ulm"}, "troops, commanders and pretender chassis"),
    ToolSpec("belief.read", "read what the intelligence staff currently believes",
             {"table": "a belief_* table", "province": "optional", "turn": "optional"},
             "rows with their confidence and how old they are"),
    ToolSpec("odds.attack", "the CALIBRATED win probability for an attack we could make",
             {"from_province": "int", "to_province": "int"},
             "p(win), the estimated defender, and which model priced it"),
    ToolSpec("history.turn", "what happened on an earlier turn: decisions, orders, refusals, battles",
             {"turn": "int"}, "that turn's transcript entry"),
    ToolSpec("map.path", "the route between two provinces",
             {"from_province": "int", "to_province": "int"}, "the path and its length in turns"),
)

#: What the model must return. Same shape every specialist returns, so the gate treats a
#: language model's proposal exactly like a net's.
OUTPUT_CONTRACT = """Answer with JSON only, in this shape:

{
  "alternatives": [
    {
      "plan": "one sentence: the route and why now",
      "route": "expand | defend | ascend | conquer:<nation id>",
      "score": 0.0,                     // your confidence this beats the held route, 0-1
      "horizon": 10,                    // turns this plan spans
      "trace": [
        {"step": "what you looked at", "saw": "the evidence", "concluded": "what it told you",
         "weight": 0.0}
      ]
    }
  ],
  "asks": ["a province to scout, a question to answer next turn"],
  "flags": [
    {"lane": "military|economy|magic|battle|diplomacy|perception",
     "concern": "what looks wrong in that lane's reasoning, in one sentence",
     "evidence": "the belief row, refusal or doctrine claim that makes you say so"}
  ]
}

Rank alternatives best first. `asks` is how you say "I do not know" in a way the harness can
act on: it becomes scouting. An empty `asks` claims you needed nothing you did not have.

`flags` is the SECOND job and often the more useful one: you are also a CHECK on the other
lanes. Read what they decided last turn and what the gate refused, and say where the reasoning
does not hold -- an army sent at odds nobody priced, a research plan whose orders were all
refused, a purse spent on a route that was abandoned. Flag it; do not fix it. Flagging is not
disagreement for its own sake: an empty `flags` list is the right answer when the staff were
right, and every flag must name the row or refusal that prompted it."""

RULES = """HOW TO ANSWER

- You are ADDITIVE. The rules chooser has already decided; you are a second opinion and a
  check on it. Your alternatives are appended to its ranked list, never substituted for it, and
  a route you do not beat on your own stated score simply loses. Nothing you do can stop the
  harness playing the turn.
- You advise; you do not command. You choose a ROUTE. The lanes write the orders and the gate
  rules on them. Never emit an order, a province to attack, or an amount of gold to spend.
- Do not do arithmetic the tools can do. Win probabilities come from `odds.attack`, costs from
  `unit.stats` and `nation.roster`. A number you estimated when you could have asked is a guess.
- Say what you are reading. Every `trace` step names the evidence it rests on: a belief row, a
  doctrine claim with its citation, a tool result, or a line of the turn page.
- Absence is not zero. "What we do not know" on the turn page is unscouted, not empty. If not
  knowing is what blocks the plan, put it in `asks` instead of assuming.
- Doctrine is other people's opinion, cited. `rules` and `lab` claims are facts -- the engine's
  own data, or something this lab measured. When they disagree, the measurement wins and you
  say so.
- The held route stands unless you can name the trigger that broke it. Changing plan every turn
  is how an empire does nothing slowly."""


def _lanes(deciders=None) -> list[str]:
    from dominions.agent.coordinator import Coordinator
    from dominions.agent.decider import DETERMINISTIC_DECIDERS

    out = []
    for lane in Coordinator.LANE_ORDER:
        served = (deciders or {}).get(lane) or DETERMINISTIC_DECIDERS.get(lane)
        name = getattr(served, "name", None) or getattr(served, "__name__", "?")
        out.append(f"{lane.value} ({name})")
    return out


def _trackers(staff=None) -> list[str]:
    if staff is not None:
        return list(getattr(staff, "names", []))
    from dominions.agent import beliefs

    return [n for n in beliefs.__all__ if n[0].isupper() and n not in
            ("BeliefStore", "TableSpec", "Tracker", "Staff", "Volatility")]


def _verbs() -> list[str]:
    from dominions.agent.tools import TOOLS as ORDER_TOOLS

    return sorted(ORDER_TOOLS)


def _doctrine_sections() -> dict[str, list[str]]:
    if not DOCTRINE.exists():
        return {}
    out = {}
    for folder in sorted(p for p in DOCTRINE.iterdir() if p.is_dir()):
        notes = sorted(n.stem for n in folder.glob("*.md"))
        if notes:
            out[folder.name] = notes
    return out


def capabilities(deciders=None, staff=None) -> dict:
    """What this harness can already do, read out of the harness. Never a written list."""
    doctrine = _doctrine_sections()
    return {
        "lanes": _lanes(deciders),
        "trackers": _trackers(staff),
        "order_verbs": _verbs(),
        "doctrine": {k: len(v) for k, v in doctrine.items()},
        "doctrine_topics": doctrine,
    }


def system_prompt(deciders=None, staff=None, nation: str | None = None) -> str:
    """The whole system prompt: who the model is, what already exists, what it may ask, and
    what its answer must look like."""
    cap = capabilities(deciders, staff)
    doctrine = "".join(f"\n  - {section}: {', '.join(topics)}"
                       for section, topics in cap["doctrine_topics"].items()) or "\n  - (none built yet)"
    return f"""You are the strategy adviser for a Dominions 6 playing agent{f" playing {nation}" if nation else ""}.

WHAT THE HARNESS ALREADY DOES — do not propose building any of this.

- Decision lanes, run in this order every turn: {", ".join(cap["lanes"])}.
  The trackers below update BEFORE any lane, so the staff report is complete when you are asked.
  Synthesis is the gate: it applies or refuses every order and records the reason.
- Intelligence staff (each writes belief rows with confidence and age): {", ".join(cap["trackers"])}.
- Orders the harness can actually write: {", ".join(cap["order_verbs"])}.
  A plan that needs a verb not on this list cannot be executed — say so instead of assuming it.
- Doctrine notes already synthesised from the corpus:{doctrine}

WHAT YOU CAN ASK FOR

{chr(10).join(t.line() for t in TOOLS)}

{RULES}

{OUTPUT_CONTRACT}"""


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nation", default=None)
    ap.add_argument("--json", action="store_true", help="print the derived capabilities instead")
    a = ap.parse_args(argv)
    print(json.dumps(capabilities(), indent=2) if a.json else system_prompt(nation=a.nation))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
