#!/usr/bin/env python3
"""The translator: a finding from play becomes a candidate change to the harness, checkable
before it costs a single training game.

THE LOOP THIS SITS IN (documents/skills.md, the self-improvement section)
    finding  ->  proposal (this module)  ->  candidate dot  ->  training-mode A/B  ->  ledger
    The language model is the PROPOSER, never the judge. Every proposal here is something a
    machine can check and a person can read, and it is tested at scale WITHOUT the model.

WHAT A PROPOSAL IS, AND WHY IT IS NOT PROSE
    An adviser flag is a sentence: "province 15 has bordered us since turn 1 with no belief and
    no scout order was ever issued". A sentence cannot be tested. A proposal is one of a fixed
    set of shapes, each with its own check:

    * `gene` -- a parameter change on a decider or playbook, with a range. CHECK: the parameter
      exists in the dot's harness.toml and the value is inside the range. MINT: a child dot
      with the new value, re-hashed, ready for `--mode training`.
    * `rule` -- a trigger the harness lacks, stated as a replayable test against the ledger
      that produced the flag: WHEN these belief rows hold, an order of this kind should have
      been issued and was not. CHECK: replay it -- the trigger must FIRE on the source game
      (else the flag was wrong) and the order must be ABSENT (else the rule already exists).
      The rule's code is written afterwards, by a person or a model, against a test that
      already exists. That is the Voyager/Eureka lesson: propose the executable, not the idea.
    * `graph_patch` -- a complete next-version strategy definition linked to claims,
      experiments, expected behavior and its rollback version. CHECK: validate its parent,
      structure, inheritance and behavioral change against the current graph library.
    * `skill`, `tracker` -- recorded with their evidence, but NOT translatable by a machine yet.
      They are refused at `mint`, loudly, rather than pretended.

FAIL LOUD
    A proposal that does not pass its own check is REJECTED with the reason and kept: a
    rejected proposal is evidence about the adviser. Nothing here edits a live dot; a change is
    always a NEW coordinate, because the composition hash is the identity.
"""
from __future__ import annotations

import json
import re
import shutil
import tomllib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from dominions.agent import dot as dotmod
from dominions.agent.beliefs.store import TableSpec

KINDS = ("gene", "rule", "graph_patch", "skill", "tracker")
STATUSES = ("proposed", "rejected", "candidate", "tested", "promoted")

#: The ledger table. Registered on a game's belief store so proposals live beside the play
#: that produced them and the transcript can show them.
PROPOSALS = TableSpec("proposal", {
    "id": "TEXT", "kind": "TEXT", "status": "TEXT", "lane": "TEXT", "concern": "TEXT",
    "evidence": "TEXT", "payload": "TEXT", "verdict": "TEXT", "source_game": "TEXT",   # `check` is an SQL word
    "child": "TEXT"}, key=("id",))


class ProposalRejected(ValueError):
    """The proposal failed its own check. Kept as a row; never minted."""


@dataclass
class Proposal:
    kind: str
    lane: str
    concern: str
    evidence: str
    payload: dict = field(default_factory=dict)
    source_game: str = ""
    turn: int = 0
    status: str = "proposed"
    check: str = ""
    child: str = ""

    @property
    def id(self) -> str:
        head = re.sub(r"[^a-z0-9]+", "_", self.concern.lower())[:40].strip("_")
        return f"{self.kind}.{self.lane}.{head}@t{self.turn}"

    def row(self) -> dict:
        return {"turn": self.turn, "turn_seen": self.turn, "confidence": 1.0, "basis": "adviser flag",
                "id": self.id, "kind": self.kind, "status": self.status, "lane": self.lane,
                "concern": self.concern, "evidence": self.evidence,
                "payload": json.dumps(self.payload, sort_keys=True), "verdict": self.check,
                "source_game": self.source_game, "child": self.child}


# -- from a flag -------------------------------------------------------------------------
#: A flag that names a parameter reads as a GENE. `expand_until=12` or `expand_until -> 12`.
_GENE = re.compile(r"\b([a-z_]{3,40})\s*(?:=|->|to)\s*(-?\d+(?:\.\d+)?)\b")
#: A flag about something that should have happened reads as a RULE. The order kind is the
#: verb the harness can write; the condition is left to the payload the caller supplies.
_RULE = re.compile(r"\bno (\w+) order", re.I)


def from_flag(flag: dict, *, turn: int, source_game: str = "") -> Proposal:
    """A flag (`lane`, `concern`, `evidence`) becomes the most specific proposal its words
    support. Nothing is inferred beyond the words: a flag that names neither a parameter nor
    a missing order is recorded as a `skill` proposal -- a question worth asking -- and is
    not translatable by a machine."""
    concern, evidence, lane = str(flag.get("concern", "")), str(flag.get("evidence", "")), str(flag.get("lane", ""))
    gene = _GENE.search(concern)
    if gene:
        name, value = gene.group(1), float(gene.group(2))
        return Proposal("gene", lane, concern, evidence, {"param": name, "value": value}, source_game, turn)
    rule = _RULE.search(concern) or _RULE.search(evidence)
    if rule:
        return Proposal("rule", lane, concern, evidence, {"missing_order": rule.group(1).lower()}, source_game, turn)
    return Proposal("skill", lane, concern, evidence, {}, source_game, turn)


# -- the checks --------------------------------------------------------------------------
def _params(dot: dotmod.Dot) -> dict[str, tuple[str, float]]:
    """Every numeric parameter a dot exposes: name -> (lane, value)."""
    out = {}
    for lane, spec in dot.harness.get("lanes", {}).items():
        for name, value in (spec.get("params") or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[name] = (lane, float(value))
    return out


#: Sane ranges for the genes we know. A gene outside its range is a typo or a hallucination,
#: and either one is a rejection, not a training run.
RANGES: dict[str, tuple[float, float]] = {
    "production_resources": (60.0, 400.0),   # a fort's prior resources a turn (agent/tactics/production.py)
    "production_rp": (10.0, 80.0),
    "expand_until": (2, 40), "conquer_ratio": (1.0, 4.0), "defend_ratio": (1.0, 4.0),
    "target_gold": (50, 5000), "queue_target_depth": (5, 200), "max_commanders_per_turn": (1, 6),
    # `threshold` is bounded below by the attack floor (military.CONQUEST_PRIORITY_PWIN).
    # KEEP THIS COMMENT ON ITS OWN LINE: it used to sit mid-line after `threshold`, and the `#`
    # swallowed the two entries that followed it, so `min_ratio` and `min_troops` silently had
    # NO range at all -- `check_gene` waved through any value for them (its own docstring says
    # an out-of-range gene "is a typo or a hallucination, and either one is a rejection"), and
    # `parameter_search` filed them as unbounded and never mutated them.
    "size_floor": (0.5, 3.0), "threshold": (0.80, 0.98),
    "min_ratio": (0.5, 3.0), "min_troops": (1, 40),
    "floor_value": (25, 1000), "max_squads_per_commander": (1, 5),
    "duels_per_turn": (0, 3), "collect_min_troops": (2, 12), "commander_backlog_cap": (1, 8), "prior_weight": (0.0, 1.0),
    # the scoring contract's gold rates ([value] params, agent/value.configure)
    "gold_provinces": (100, 3000), "gold_forts": (300, 5000), "gold_research": (2, 40), "gold_dominion": (20, 1000),
    "gold_army_size": (10, 200), "gold_victory_points": (1000, 50000), "horizon_turns": (3, 30),
    "win_gold": (5000, 100000), "milestone_gold": (0, 10000), "discount": (0.7, 0.99),
    "pd_max": (0, 30), "pd_share": (0.0, 0.5),
}


def check_gene(p: Proposal, dot: dotmod.Dot) -> Proposal:
    name, value = p.payload["param"], float(p.payload["value"])
    params = _params(dot)
    if name not in params:
        raise ProposalRejected(f"{dot.coordinate} has no parameter {name!r}; it has {sorted(params)}")
    lo, hi = RANGES.get(name, (float("-inf"), float("inf")))
    if not lo <= value <= hi:
        raise ProposalRejected(f"{name}={value} is outside its range [{lo}, {hi}]")
    lane, current = params[name]
    if value == current:
        raise ProposalRejected(f"{name} is already {current}; nothing to test")
    p.payload.update({"lane": lane, "from": current})
    p.status, p.check = "candidate", f"{name}: {current} -> {value} in [{lo}, {hi}]"
    return p


def check_rule(p: Proposal, ledger) -> Proposal:
    """Replay the rule's premise against the game that produced it.

    `payload["when"]` is `{"table": ..., "where": {...}}` -- the belief rows that must hold.
    The trigger must FIRE there (else the flag was wrong), and no order of the missing kind
    may exist in `order_audit` on that turn (else the rule already exists and fired).
    """
    when, missing = p.payload.get("when"), p.payload.get("missing_order")
    if not when or not missing:
        raise ProposalRejected("a rule needs `when` (table + where) and `missing_order`")
    rows = ledger.query(when["table"], turn=p.turn, **when.get("where", {}))
    if not rows:
        raise ProposalRejected(f"the premise does not hold on turn {p.turn}: no {when['table']} rows for {when.get('where')}")
    issued = [a for a in ledger.query("order_audit", turn=p.turn) if a["method"] == missing]
    if issued:
        raise ProposalRejected(f"a {missing!r} order WAS issued on turn {p.turn}; the rule already exists")
    p.status, p.check = "candidate", f"premise holds on t{p.turn} ({len(rows)} row(s)); no {missing!r} order issued"
    return p


def check(p: Proposal, *, dot: dotmod.Dot | None = None, ledger=None, graphs=None) -> Proposal:
    try:
        if p.kind == "gene":
            if dot is None:
                raise ProposalRejected("a gene needs the dot it would change")
            return check_gene(p, dot)
        if p.kind == "rule":
            if ledger is None:
                raise ProposalRejected("a rule needs the ledger it came from")
            return check_rule(p, ledger)
        if p.kind == "graph_patch":
            if graphs is None:
                raise ProposalRejected("a graph patch needs the versioned graph library it would change")
            try:
                from dominions.agent.adaptive_strategy import GraphPatch, validate_graph_patch
                patch = GraphPatch.from_dict(p.payload)
                validate_graph_patch(patch, graphs)
            except (TypeError, ValueError) as exc:
                raise ProposalRejected(str(exc)) from exc
            p.status = "candidate"
            p.check = (f"{patch.parent_id} v{patch.parent_version} -> "
                       f"v{patch.replacement.version}; {len(patch.claims)} claim(s), "
                       f"{len(patch.experiments)} experiment(s)")
            return p
        raise ProposalRejected(f"{p.kind!r} proposals are recorded but not machine-checkable yet")
    except ProposalRejected as exc:
        p.status, p.check = "rejected", str(exc)
        return p


# -- minting a candidate dot -------------------------------------------------------------
def next_coordinate(parent: str, dots_root: Path = dotmod.DOTS_ROOT) -> str:
    stem, _, n = parent.rpartition(".")
    k = int(n) + 1 if n.isdigit() else 1
    while (Path(dots_root) / f"{stem}.{k}").exists():
        k += 1
    return f"{stem}.{k}"


def mint(p: Proposal, dot: dotmod.Dot, *, dots_root: Path = dotmod.DOTS_ROOT) -> dotmod.Dot:
    """A NEW dot carrying the gene. Never edits the parent: the composition hash is the
    identity, and a changed file under an old coordinate is how two runs stop being
    comparable."""
    if p.kind != "gene":
        raise ProposalRejected(f"only a gene can be minted by a machine today; this is a {p.kind!r}")
    if p.status != "candidate":
        raise ProposalRejected(f"only a candidate can be minted; this proposal is {p.status!r}: {p.check}")
    child = next_coordinate(dot.coordinate, dots_root)
    dest = Path(dots_root) / child
    shutil.copytree(dot.path, dest)
    harness = dest / "harness.toml"
    text = harness.read_text()
    name, value, lane = p.payload["param"], p.payload["value"], p.payload["lane"]
    shown = int(value) if float(value).is_integer() else value
    new, n = re.subn(rf"(\b{re.escape(name)}\s*=\s*)-?\d+(?:\.\d+)?", rf"\g<1>{shown}", text, count=1)
    if n != 1:
        shutil.rmtree(dest)
        raise ProposalRejected(f"could not find `{name} = ...` in {harness}")
    harness.write_text(new)
    manifest = tomllib.loads((dest / "manifest.toml").read_text())
    comps = {k: {"role": c["role"], "kind": c.get("kind", "file"), "pointer": c["pointer"],
                 "source": c.get("source", c["pointer"])} for k, c in manifest["components"].items()}
    # A TRIAL, not a candidate for the default: `dot.latest()` skips a trial until the gate
    # promotes it, so minting ten children never changes what the next batch plays.
    dotmod.write_manifest(dest, coordinate=child, parent=dot.coordinate, tier="trial", components=comps)
    (dest / "PROPOSAL.md").write_text(
        f"# {child}\n\nMinted {date.today()} from `{dot.coordinate}` by a proposal.\n\n"
        f"- kind: {p.kind}\n- lane: {lane}\n- change: {name} {p.payload.get('from')} -> {shown}\n"
        f"- concern: {p.concern}\n- evidence: {p.evidence}\n- source game: {p.source_game}, turn {p.turn}\n"
        f"- check: {p.check}\n\nTest it: `harness_play.py --coordinate {child} --mode training --games 8`\n")
    p.child = child
    return dotmod.load(child, dots_root=dots_root)


# -- the ledger --------------------------------------------------------------------------
def record(store, proposals: list[Proposal]) -> int:
    store.register(PROPOSALS)
    return store.write("proposal", [p.row() for p in proposals]) if proposals else 0
