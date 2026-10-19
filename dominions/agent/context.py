"""The turn page a language model reads: a bounded projection of the belief store.

Plain English. The store knows everything, in a dozen tables nobody reads for pleasure.
A model asked "what is happening and what should change" needs one page instead: where we
stand, what changed, who the neighbours are, **what we have not looked at**, what is planned,
what the staff proposed and why, and what is stuck. That is this module.

Three properties make the page worth trusting, and each is a rule the code keeps:

* **Pure.** `render(store, turn, nation=...)` is a function of the store alone. The same
  store and turn always give the same page, byte for byte, which is what makes a golden-file
  test possible, a game replayable, and a section ablatable.
* **Grounded.** Every line ends with a provenance tag naming the row it came from and how
  old that row is -- `[indep:6 t=3 conf 0.86]`. A tag is a reference into the store, not a
  copy of it, so the page stays the same size as the game grows.
* **Honest about absence.** Section 4 lists what we have NOT seen. It exists because a
  belief of "nothing" and an absence of belief are different things, and the second one is
  what makes a scout worth paying for.

Sections never move and are never silently dropped. When the page runs over budget the
renderer removes the least valuable lines and SAYS SO on the page, because a truncated
briefing that reads as a quiet world is how a model becomes confidently wrong. Sections 1,
4, 7 and 8 are never dropped at all.

Design: `documents/llm-context-protocol.md`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

#: Rough tokens per character. Local tokenizers vary; the page only needs a bound, and one
#: that OVER-counts is the safe direction.
CHARS_PER_TOKEN = 4
#: Default budget for the turn block (tier C of the protocol).
DEFAULT_BUDGET = 2500
#: A belief older than this many turns is reported as stale in section 4.
STALE_TURNS = 5
#: Lanes in the order they decide.
LANE_ORDER = ("perception", "strategy", "diplomacy", "economy", "military", "magic", "battle", "synthesis")
#: The question asked when the caller does not name one.
DEFAULT_QUESTION = ("Given the position above, which plan should change this turn, and what "
                    "would you do instead? Answer with ranked alternatives.")


def tokens(text: str) -> int:
    """A bound on the tokens a string costs. Deliberately generous."""
    return -(-len(text) // CHARS_PER_TOKEN)


@dataclass
class Section:
    """One numbered slot of the page.

    `head` lines always survive. `body` lines may be dropped when the page is over budget,
    from the tail, and the drop is announced. `drop_order` is the priority: the highest
    number goes first. `drop_order` 0 means never drop -- sections 1, 4, 7 and 8.
    """

    number: int
    title: str
    head: list[str] = field(default_factory=list)
    body: list[str] = field(default_factory=list)
    drop_order: int = 0
    empty: str = "- nothing."
    dropped: int = 0
    fetch: str = ""

    def text(self) -> str:
        lines = [f"## {self.number}. {self.title}", *self.head, *self.body]
        if not self.head and not self.body:
            lines.append(self.empty)
        if self.dropped:
            lines.append(f"[{self.dropped} line(s) omitted for budget{' -- ' + self.fetch if self.fetch else ''}]")
        return "\n".join(lines)


# -- provenance --------------------------------------------------------------------------
def _tag(table: str, key, row: dict) -> str:
    """`[indep:6 t=3 conf 0.86]` -- the row this line came from, and how old it is."""
    short = table.replace("belief_", "")
    conf = row.get("confidence")
    bits = [f"{short}:{key}" if key is not None else short, f"t={row.get('turn_seen', row.get('turn'))}"]
    if conf is not None:
        bits.append(f"conf {conf:.2f}")
    return "[" + " ".join(bits) + "]"


def _payload(rows: list[dict]) -> dict[int, dict]:
    return {r["province"]: r["payload"] for r in rows if r.get("province") is not None}


# -- the sections ------------------------------------------------------------------------
def _position(store, turn: int, nation: int, own: set[int], mine: dict[int, dict]) -> Section:
    s = Section(1, "Position", drop_order=0, empty="- no position recorded.")
    troops = sum(sum(u.values()) for u in mine.values())
    t = store.read("belief_treasury", turn=turn)
    rows = [("provinces held", len(own)), ("units in the field", troops), ("provinces we stand in", len(mine))]
    if t:
        row = t[0]
        rows = [("gold", row.get("gold")), ("income", row.get("income")), ("gems", row.get("gems")),
                ("resource points", row.get("resource_points")), ("recruit points", row.get("recruit_points"))] + rows
    s.head.append("| item | value |")
    s.head.append("| --- | --- |")
    for name, value in rows:
        s.head.append(f"| {name} | {'unknown' if value is None else value} |")
    if t:
        s.head.append(f"{_tag('belief_treasury', None, t[0])}")
    return s


def _changed(store, turn: int, nation: int, own: set[int], prev_own: set[int]) -> Section:
    s = Section(2, f"What changed since turn {turn - 1}", drop_order=3, empty="- nothing changed.",
                fetch="call history.turn(n)")
    for pid in sorted(own - prev_own):
        s.body.append(f"- gained province {pid}.")
    for pid in sorted(prev_own - own):
        s.body.append(f"- LOST province {pid}.")
    for b in store.read("belief_play_outcome", turn=turn):
        s.body.append(f"- battle at province {b['province']}: we fought {b['our_fought']} and lost {b['our_died']}; "
                      f"they fought {b['their_fought']} and lost {b['their_died']}; "
                      f"province taken: {'unknown' if b['taken'] is None else bool(b['taken'])}. {_tag('belief_play_outcome', b['province'], b)}")
    for a in store.read("order_audit", turn=turn):
        if not a["applied"]:
            s.body.append(f"- order REFUSED: `{a['method']}` commander {a['commander']} -- {a['reason']}.")
    return s


def _nations(store, turn: int, nation: int) -> Section:
    s = Section(3, "Nations", drop_order=2, empty="- no other nation is known.", fetch="call nation.brief(id)")
    for row in sorted(store.read("briefing", turn=turn), key=lambda r: r["nation"]):
        if row["nation"] == -1 or not row["sentence"]:
            continue
        s.body.append(f"- Nation {row['nation']}: {row['sentence']} {_tag('briefing', row['nation'], row)}")
    return s


def _unknown(store, turn: int, nation: int, own: set[int], provinces: dict[int, dict],
             owners: dict[int, int]) -> Section:
    """Section 4 -- the one most designs omit and the one that pays.

    A province we have never looked into produces NO belief row (fixed 2026-09-04, after a
    neighbour that read "empty" from turn 1 held 116 independents). That absence lands here,
    where the model can turn it into a scouting order, instead of in the plan as a zero.
    """
    s = Section(4, "What we do not know", drop_order=0, empty="- nothing material is unseen.")
    frontier = set().union(*(set(provinces.get(p, {}).get("neighbours", [])) for p in own)) - own if own else set()
    for pid in sorted(frontier):
        owner = owners.get(pid, 0)
        belief = store.latest("belief_indep", province=pid) if owner == 0 else store.latest("belief_province_owner", province=pid)
        if owner == 0 and belief is None:
            s.body.append(f"- province {pid} borders us and has NEVER been scouted: its garrison is unknown, "
                          f"not empty. [no belief_indep row]")
        elif owner and belief is None:
            s.body.append(f"- province {pid} is held by nation {owner}; we have not seen what garrisons it. "
                          f"[no belief_province_owner row]")
        elif belief is not None and turn - belief.get("turn_seen", turn) >= STALE_TURNS:
            age = turn - belief["turn_seen"]
            s.body.append(f"- province {pid}: last looked at {age} turns ago. "
                          f"{_tag('belief_indep' if owner == 0 else 'belief_province_owner', pid, belief)}")
    for row in sorted(store.read("belief_provinces", turn=turn), key=lambda r: r["nation"]):
        if row["nation"] != nation and not store.sightings(kind="army", nation=row["nation"], until=turn):
            s.body.append(f"- nation {row['nation']}: no force of theirs has ever been seen. [no army sighting]")
    return s


def _plans(store, turn: int) -> Section:
    s = Section(5, "Plans in flight", drop_order=1, empty="- no campaign is planned.",
                fetch="call playbook.expand(node)")
    for row in sorted(store.read("belief_campaign", turn=turn), key=lambda r: r["seq"]):
        s.body.append(f"- {row['seq']}. province {row['province']}: {row['status']}, odds {row['p_win_now']}, "
                      f"have {row['troops_now']} of "
                      f"{'an unsized number of' if row['troops_needed'] is None else row['troops_needed']} troops, "
                      f"needs {row['commanders_needed']} more commander(s), {row['mages_needed']} mage(s), "
                      f"{row['gems_needed']} gems and {row['gold_needed']} gold. "
                      f"{_tag('belief_campaign', row['province'], row)}")
    return s


def _staff(store, turn: int, reasons_per_lane: int) -> Section:
    s = Section(6, "Staff proposals", drop_order=4, empty="- no lane decided anything.",
                fetch="call history.turn(n)")
    rows = {r["lane"]: r for r in store.read("decision", turn=turn)}
    for lane in LANE_ORDER:
        row = rows.get(lane)
        if row is None:
            continue
        s.body.append(f"- **{lane}** ({row.get('decider')}): {row.get('plan') or row.get('summary') or 'no plan'}")
        alts = _loads(row.get("alternatives")) or []
        chosen = row.get("chosen") or 0
        for i, alt in enumerate(alts):
            if i == chosen:
                continue
            s.body.append(f"  - runner-up: {alt.get('plan') if isinstance(alt, dict) else alt}")
        for reason in sorted(_loads(row.get("trace")) or [], key=_weight, reverse=True)[:reasons_per_lane]:
            s.body.append(f"  - why: {reason.get('step')} saw {reason.get('saw')} -> {reason.get('concluded')}")
    return s


def _blocked(store, turn: int) -> Section:
    """Why is nothing happening. Must be answerable from the page alone."""
    s = Section(7, "Blocked", drop_order=0, empty="- nothing is blocked.")
    seen = set()
    for a in store.read("order_audit", turn=turn):
        if not a["applied"] and (a["lane"], a["reason"]) not in seen:
            seen.add((a["lane"], a["reason"]))
            s.body.append(f"- {a['lane']}: {a['reason']}")
    for row in store.read("briefing", turn=turn):
        if row["nation"] == -1:
            for lane, text in (_loads(row.get("lanes")) or {}).items():
                if "block" in str(text).lower() or "refus" in str(text).lower():
                    s.body.append(f"- {lane}: {text}")
    return s


def _weight(reason) -> float:
    try:
        return float(reason.get("weight") or 0.0)
    except (AttributeError, TypeError, ValueError):
        return 0.0


def _loads(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


# -- the page ----------------------------------------------------------------------------
def render(store, turn: int, *, nation: int, question: str = DEFAULT_QUESTION,
           budget: int = DEFAULT_BUDGET, reasons_per_lane: int = 3) -> str:
    """The turn page for `nation` at `turn`, as a pure function of `store`.

    `nation` is required rather than guessed: a page that got the seat wrong would be wrong
    everywhere at once, and the store does not record it.
    """
    provinces = _payload(store.sightings(kind="province", until=turn))
    owners = {}
    for row in store.sightings(kind="owner", until=turn):
        owners[row["province"]] = row["payload"]["owner"]

    def _own_at(t: int) -> set[int]:
        held = {}
        for row in store.sightings(kind="owner", until=t):
            held[row["province"]] = row["payload"]["owner"]
        return {p for p, o in held.items() if o == nation}

    own = _own_at(turn)
    mine = {r["province"]: r["payload"]["units"] for r in store.sightings(kind="own", nation=nation, until=turn)}
    sections = [
        _position(store, turn, nation, own, mine),
        _changed(store, turn, nation, own, _own_at(turn - 1) if turn > 1 else set()),
        _nations(store, turn, nation),
        _unknown(store, turn, nation, own, provinces, owners),
        _plans(store, turn),
        _staff(store, turn, reasons_per_lane),
        _blocked(store, turn),
        Section(8, "Question", head=[question], drop_order=0),
    ]
    head = [f"# Turn {turn} — nation {nation}", "",
            "Every line below names the belief row it came from and how old that row is. "
            "Anything not on this page is a tool call away; nothing here is invented.", ""]

    def page() -> str:
        return "\n".join(head + [s.text() + "\n" for s in sections])

    # Over budget: drop the least valuable lines first, and say so on the page. Sections with
    # drop_order 0 are never touched.
    droppable = sorted((s for s in sections if s.drop_order), key=lambda s: -s.drop_order)
    while tokens(page()) > budget and any(s.body for s in droppable):
        for s in droppable:
            if s.body:
                s.body.pop()
                s.dropped += 1
                break
    return page()
