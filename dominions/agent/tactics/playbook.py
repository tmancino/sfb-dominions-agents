"""Playbooks: a battle recipe as DATA, matched to the enemy we believe we face.

Plain English. A playbook says "against a force that looks like THIS, group our soldiers
like THAT, and give each group this formation, this order and this spot on the field". It
names ROLES (`tactics.roles`), never unit types, so one play covers a nation's army, an
independent tribe, summons and neutral monsters alike -- whatever the roster, the roles are
the same vocabulary.

Three properties are deliberate, because they are what a genetic algorithm and a later
learned policy need:

  * every number is addressed. `parameters()` returns an ordered `{path: value}` of every
    tunable (match thresholds, placements), and `with_parameters()` returns a NEW playbook
    with those numbers replaced -- a genome is a vector over these keys, crossover is a dict
    merge, and nothing about the engine changes when a genome does;
  * every choice is traced. `plan()` returns `Reason` steps naming the play that won, the
    plays that lost and why, and the profile confidence that scaled the score;
  * an unknown enemy is a normal case. A playbook file must carry exactly one `default`
    play, which answers when nothing matches or when the profile is a guess.

See `documents/strategy-graph-and-playbooks.md` for where playbooks sit in the strategy
graph and how they are graded (the decoded battle block, `formats/trn_battles.py`).
"""
from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

from dominions.agent.tactics.force import ForceProfile
from dominions.agent.tactics.roles import RoleBook
from dominions.agent.types import Reason
from dominions.formats import decode_2h as D

PLAYBOOK_DIR = Path(__file__).with_name("playbooks")

_OPS = {"gte": lambda a, b: a >= b, "lte": lambda a, b: a <= b,
        "gt": lambda a, b: a > b, "lt": lambda a, b: a < b, "eq": lambda a, b: a == b}


class PlaybookError(ValueError):
    """A playbook names a role, an order, a target, a formation or a fact the engine cannot
    resolve. Raised at LOAD time -- a play never fails silently in the middle of a turn."""


@dataclass(frozen=True)
class Condition:
    fact: str           # "enemy.share.archer", "enemy.size", "ours.share.heavy_infantry", "enemy.confidence"
    op: str
    value: float

    def holds(self, facts: dict[str, float]) -> bool:
        if self.fact not in facts:
            raise PlaybookError(f"condition names fact {self.fact!r}, which the tactician does not compute")
        return _OPS[self.op](facts[self.fact], self.value)

    def strength(self, facts: dict[str, float]) -> float:
        """How far past the bar we are, 0..1 -- a play that fits by a mile outranks one that
        just scrapes in. Equality conditions score 1 when they hold."""
        got = facts[self.fact]
        if self.op in ("gte", "gt"):
            return min(1.0, (got - self.value) / max(abs(self.value), 1.0) + 0.5)
        if self.op in ("lte", "lt"):
            return min(1.0, (self.value - got) / max(abs(self.value), 1.0) + 0.5)
        return 1.0


@dataclass(frozen=True)
class Assignment:
    roles: tuple[str, ...]
    squad: str
    formation: str
    order: str
    target: str
    x: int = 0
    y: int = 0
    employment: str | None = None


@dataclass(frozen=True)
class Play:
    id: str
    when: tuple[Condition, ...]
    assignments: tuple[Assignment, ...]
    fallback: str = "garrison"
    priority: float = 1.0
    is_default: bool = False

    def matches(self, facts: dict[str, float]) -> bool:
        return all(c.holds(facts) for c in self.when)

    def fit(self, facts: dict[str, float]) -> float:
        if not self.when:
            return 0.5
        return sum(c.strength(facts) for c in self.when) / len(self.when)


@dataclass(frozen=True)
class SquadPlan:
    """One squad this playbook wants on the field, and how it should behave."""
    name: str
    unit_ids: tuple[int, ...]
    roles: tuple[str, ...]
    formation: str
    order: str
    target: str
    x: int
    y: int


@dataclass(frozen=True)
class BattlePlan:
    play_id: str
    squads: tuple[SquadPlan, ...]
    left_in_garrison: tuple[int, ...]
    trace: tuple[Reason, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Playbook:
    id: str
    plays: tuple[Play, ...]
    source: Path | None = None
    roles_fingerprint: str = ""
    employment_weights: dict = field(default_factory=dict)

    # ---- identity ------------------------------------------------------------------
    def fingerprint(self) -> str:
        """A hash over the plays AND the role taxonomy they speak: change either and this is a
        different playbook, which is what the dot manifest records."""
        h = hashlib.sha256()
        for k, v in self.parameters().items():
            h.update(f"{k}={v}\n".encode())
        for p in self.plays:
            for a in p.assignments:
                h.update(f"{p.id}:{a.squad}:{','.join(a.roles)}:{a.formation}:{a.order}:{a.target}:{a.employment}\n".encode())
        h.update(self.roles_fingerprint.encode())
        return h.hexdigest()[:16]

    # ---- the GA surface ------------------------------------------------------------
    def parameters(self) -> dict[str, float]:
        """Every tunable number, addressed: `<play>.when.<fact>`, `<play>.<squad>.x|y`,
        `<play>.priority`. Ordered, so a genome is a stable vector."""
        out: dict[str, float] = {}
        for p in self.plays:
            out[f"{p.id}.priority"] = p.priority
            for c in p.when:
                out[f"{p.id}.when.{c.fact}"] = c.value
            for a in p.assignments:
                out[f"{p.id}.{a.squad}.x"] = float(a.x)
                out[f"{p.id}.{a.squad}.y"] = float(a.y)
        for profile, terms in sorted(self.employment_weights.items()):
            for feature, weight in sorted(terms.items()):
                out[f"employment.{profile}.{feature}"] = float(weight)
        return out

    def with_parameters(self, values: dict[str, float]) -> "Playbook":
        """A NEW playbook with those parameter keys replaced. Unknown keys raise -- a genome
        that no longer fits its playbook is a bug, never a silent no-op."""
        known = self.parameters()
        unknown = [k for k in values if k not in known]
        if unknown:
            raise PlaybookError(f"parameters not in this playbook: {unknown}")
        plays = []
        for p in self.plays:
            when = tuple(replace(c, value=values.get(f"{p.id}.when.{c.fact}", c.value)) for c in p.when)
            assigns = tuple(replace(a, x=int(values.get(f"{p.id}.{a.squad}.x", a.x)),
                                    y=int(values.get(f"{p.id}.{a.squad}.y", a.y))) for a in p.assignments)
            plays.append(replace(p, when=when, assignments=assigns,
                                 priority=values.get(f"{p.id}.priority", p.priority)))
        weights = {profile: dict(terms) for profile, terms in self.employment_weights.items()}
        for profile, terms in weights.items():
            for feature in terms:
                terms[feature] = values.get(f"employment.{profile}.{feature}", terms[feature])
        from dominions.agent.tactics.employment import validate

        validate(weights)
        return replace(self, plays=tuple(plays), employment_weights=weights)

    # ---- use -----------------------------------------------------------------------
    def choose(self, enemy: ForceProfile, ours: dict[str, int], roles: tuple[str, ...] = ()) -> tuple[Play, list[Reason]]:
        facts = battle_facts(enemy, ours, roles)
        trace = [Reason("enemy profile", enemy.as_dict(), f"{enemy.basis} basis, confidence {enemy.confidence}")]
        scored: list[tuple[float, Play]] = []
        for play in self.plays:
            if play.is_default:
                continue
            if not play.matches(facts):
                failed = [f"{c.fact} {c.op} {c.value} (is {facts.get(c.fact)})" for c in play.when if not c.holds(facts)]
                trace.append(Reason("play refused", {"play": play.id}, failed))
                continue
            score = play.fit(facts) * play.priority * max(enemy.confidence, 0.1)
            scored.append((score, play))
            trace.append(Reason("play matched", {"play": play.id, "fit": round(play.fit(facts), 2),
                                                 "priority": play.priority, "confidence": enemy.confidence},
                                {"score": round(score, 3)}, weight=score))
        default = next(p for p in self.plays if p.is_default)
        if not scored:
            trace.append(Reason("chosen", {"play": default.id}, "nothing matched -- the default play answers"))
            return default, trace
        scored.sort(key=lambda t: -t[0])
        best_score, best = scored[0]
        trace.append(Reason("chosen", {"play": best.id, "score": round(best_score, 3)},
                            f"beat {[p.id for _, p in scored[1:]] or ['the default']}", weight=best_score))
        return best, trace

    def plan(self, enemy: ForceProfile, units: list[dict], book: RoleBook) -> BattlePlan:
        """Group `units` (own, unsquadded, one province) into squads per the winning play.
        Whatever no assignment claims stays in the garrison -- stated, never accidental."""
        by_role: dict[str, list[dict]] = {}
        for u in units:
            by_role.setdefault(book.role(u["type_id"]), []).append(u)
        ours = {r: len(v) for r, v in by_role.items()}
        play, trace = self.choose(enemy, ours, book.role_names)
        squads: list[SquadPlan] = []
        claimed: set[int] = set()
        jobs = {}
        if self.employment_weights:
            from dominions.agent.tactics.employment import assess

            profiles = [a.employment for a in play.assignments if a.employment]
            for unit in units:
                row = assess(unit, book.facts.get(unit['type_id']), enemy,
                             self.employment_weights, profiles)
                jobs[unit['instance_id']] = row['selected']
                trace.append(Reason('troop employment', {'unit': unit['instance_id'], **row},
                                    row['selected'] or 'unavailable or unknown'))
        for a in play.assignments:
            picked = ([u for u in units if a.employment and jobs.get(u['instance_id']) == a.employment
                       and u['instance_id'] not in claimed] if self.employment_weights else
                      [u for r in a.roles for u in by_role.get(r, []) if u["instance_id"] not in claimed])
            if not picked:
                trace.append(Reason("squad empty", {"squad": a.squad, "roles": list(a.roles)}, "no unit of those roles"))
                continue
            claimed.update(u["instance_id"] for u in picked)
            squads.append(SquadPlan(name=a.squad, unit_ids=tuple(u["instance_id"] for u in picked),
                                    roles=a.roles, formation=a.formation, order=a.order, target=a.target, x=a.x, y=a.y))
            trace.append(Reason("squad formed", {"squad": a.squad, "roles": list(a.roles), "n": len(picked)},
                                {"formation": a.formation, "order": a.order, "target": a.target, "place": [a.x, a.y]}))
        left = tuple(u["instance_id"] for u in units if u["instance_id"] not in claimed)
        if left:
            trace.append(Reason("garrison", {"n": len(left)}, f"reserve, unavailable, unknown or no usable assignment -- {play.fallback}"))
        return BattlePlan(play_id=play.id, squads=tuple(squads), left_in_garrison=left, trace=tuple(trace))


def battle_facts(enemy: ForceProfile, ours: dict[str, int], roles: tuple[str, ...] = ()) -> dict[str, float]:
    """The fact table a play's `when` may read. EVERY role in the taxonomy gets a share, 0
    when nobody fielded it, so a condition on cavalry is False in an infantry fight rather
    than an error -- `roles` is `RoleBook.role_names`."""
    facts: dict[str, float] = {"enemy.size": float(enemy.size), "enemy.confidence": float(enemy.confidence),
                               "ours.size": float(sum(ours.values()))}
    for role in tuple(roles) + ("unknown",):
        facts[f"enemy.share.{role}"] = 0.0
        facts[f"ours.share.{role}"] = 0.0
    for role, share in enemy.shares.items():
        facts[f"enemy.share.{role}"] = share
    total = sum(ours.values()) or 1
    for role, n in ours.items():
        facts[f"ours.share.{role}"] = n / total
    return facts


def _condition(fact: str, spec: dict) -> Condition:
    op = spec.get("op", "gte")
    if op not in _OPS:
        raise PlaybookError(f"condition on {fact!r} uses operator {op!r}; known: {sorted(_OPS)}")
    return Condition(fact=fact, op=op, value=float(spec["value"]))


def load(path: Path, book: RoleBook) -> Playbook:
    doc = tomllib.loads(Path(path).read_text())
    plays: list[Play] = []
    known_roles = set(book.role_names) | {"unknown"}
    orders = set(D.BATTLE_ORDERS.values())
    targets = set(D.TARGETS.values())
    formations = set(D.FORMATIONS.values())
    for entry in doc.get("play", []):
        assigns = []
        for a in entry.get("assign", []):
            roles = tuple(a["roles"])
            bad = [r for r in roles if r not in known_roles]
            if bad:
                raise PlaybookError(f"play {entry['id']!r} names roles {bad} that {book.rules_path.name} does not define")
            for field_name, allowed in (("formation", formations), ("order", orders), ("target", targets)):
                if a[field_name] not in allowed:
                    raise PlaybookError(f"play {entry['id']!r} squad {a['squad']!r}: {field_name} {a[field_name]!r} "
                                        f"is not a decoded code ({sorted(allowed)})")
            place = a.get("place", {})
            assigns.append(Assignment(roles=roles, squad=a["squad"], formation=a["formation"], order=a["order"],
                                      target=a["target"], x=int(place.get("x", 0)), y=int(place.get("y", 0)),
                                      employment=a.get("employment")))
        when = tuple(_condition(f, s) for f, s in (entry.get("when") or {}).items())
        is_default = bool(entry.get("default", False))
        if is_default and when:
            raise PlaybookError(f"play {entry['id']!r} is the default and may not carry conditions")
        plays.append(Play(id=entry["id"], when=when, assignments=tuple(assigns),
                          fallback=entry.get("fallback", "garrison"), priority=float(entry.get("priority", 1.0)),
                          is_default=is_default))
    defaults = [p for p in plays if p.is_default]
    if len(defaults) != 1:
        raise PlaybookError(f"{path} carries {len(defaults)} default plays; exactly one is required "
                            "(an unknown enemy is a normal case, not an error)")
    weights = {}
    if doc.get('employment_genome'):
        from dominions.agent.tactics.employment import FEATURES, validate
        from omegaconf import OmegaConf

        weights = OmegaConf.to_container(OmegaConf.load(Path(path).parent / doc['employment_genome']))
        validate(weights)
        weights = {profile: {feature: terms.get(feature, 0.0) for feature in FEATURES}
                   for profile, terms in weights.items()}
        if any(a.employment not in weights for p in plays for a in p.assignments):
            raise PlaybookError('each employment assignment must name a genome profile')
    return Playbook(employment_weights=weights, id=doc.get("id", Path(path).stem), plays=tuple(plays), source=Path(path),
                    roles_fingerprint=hashlib.sha256(book.rules_path.read_bytes()).hexdigest()[:16])
