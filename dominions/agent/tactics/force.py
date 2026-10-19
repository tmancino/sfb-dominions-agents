"""What are we about to fight? -- any count of unit types into a `ForceProfile`.

Plain English. Before the playbook can pick a plan it needs one honest description of
the enemy: how big, made of what, and how sure we are. The same description is built
from whatever evidence exists, best first:

  1. a DECODED BATTLE at that province (`formats.trn_battles`) -- exact, the ground truth;
  2. the province's believed garrison (`belief_indep`, the two visible lines plus the
     model's estimate of the rest) -- partial;
  3. a nation's units seen there (`Observation.sightings`) -- partial and stale;
  4. nothing -- an `unknown` profile, which the playbook must still be able to answer
     (its `default` play), because "we do not know" is a normal state, not an error.

`confidence` says which of those it came from and how much of the force was actually
observed. `shares` are by ROLE (`tactics.roles`), so a playbook keyed by roles works for
independents, a nation's army, summons and neutral monsters alike -- nothing in it names
a unit type.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from dominions.agent.tactics.roles import RoleBook

#: Evidence tiers, best first. `confidence` is scaled by the share of the force observed.
BASIS_BATTLE = "battle"          # a decoded fight at that province
BASIS_BELIEF = "belief"          # the independents model / garrison lines
BASIS_SIGHTING = "sighting"      # units seen there
BASIS_UNKNOWN = "unknown"


@dataclass(frozen=True)
class ForceProfile:
    """One side of a coming fight, described by role."""

    size: int
    roles: dict[str, int] = field(default_factory=dict)
    basis: str = BASIS_UNKNOWN
    confidence: float = 0.0
    observed: int = 0                       # units actually seen (the rest is model estimate)
    nation: int | None = None
    province: int | None = None

    @property
    def shares(self) -> dict[str, float]:
        if not self.size:
            return {}
        return {r: n / self.size for r, n in self.roles.items()}

    def share(self, *roles: str) -> float:
        return sum(self.shares.get(r, 0.0) for r in roles)

    @property
    def known(self) -> bool:
        return self.basis != BASIS_UNKNOWN and self.size > 0

    def as_dict(self) -> dict:
        return {"size": self.size, "roles": dict(self.roles), "basis": self.basis,
                "confidence": round(self.confidence, 2), "observed": self.observed,
                "nation": self.nation, "province": self.province}


def from_counts(counts: dict[int, int], book: RoleBook, *, basis: str, observed: int | None = None,
                size: int | None = None, nation: int | None = None, province: int | None = None) -> ForceProfile:
    """A profile from `{type_id: n}`. `size` may exceed the counted units when a model
    estimates a larger force than the two visible lines show; confidence is then the
    observed share, so a playbook can prefer a cautious play when most of it is guessed."""
    counted = sum(counts.values())
    total = int(size if size is not None else counted)
    seen = counted if observed is None else int(observed)
    base = {BASIS_BATTLE: 1.0, BASIS_BELIEF: 0.7, BASIS_SIGHTING: 0.5, BASIS_UNKNOWN: 0.0}[basis]
    coverage = (seen / total) if total else 0.0
    return ForceProfile(size=total, roles=book.roles_of(counts), basis=basis,
                        confidence=round(base * min(1.0, coverage), 3), observed=seen,
                        nation=nation, province=province)


def unknown(province: int | None = None, nation: int | None = None) -> ForceProfile:
    return ForceProfile(size=0, roles={}, basis=BASIS_UNKNOWN, confidence=0.0, observed=0,
                        nation=nation, province=province)


def enemy_at(province: int, obs, store, book: RoleBook, *, nation_id: int | None = None) -> ForceProfile:
    """The best profile available for `province`, by the evidence order in the module
    docstring. Never raises and never invents: an unseen province returns `unknown`."""
    for b in getattr(obs, "battles", []) or []:
        if b.get("province") != province:
            continue
        for n, comp in (b.get("composition") or {}).items():
            if nation_id is None or n != nation_id:
                return from_counts({int(t): c for t, c in comp.items()}, book, basis=BASIS_BATTLE,
                                   nation=int(n), province=province)
    if store is not None:
        rows = [r for r in store.read("belief_indep", turn=getattr(obs, "turn", None)) if r.get("province") == province]
        row = rows[-1] if rows else None
        if row:
            counts = _counts_from_belief(row, obs, province)
            if counts:
                return from_counts(counts, book, basis=BASIS_BELIEF, observed=sum(counts.values()),
                                   size=int(row.get("size_est") or sum(counts.values())), nation=0, province=province)
    seen = {}
    for s in getattr(obs, "sightings", []) or []:
        if s.get("province") == province and (nation_id is None or s.get("nation") != nation_id):
            seen[int(s["type_id"])] = seen.get(int(s["type_id"]), 0) + int(s.get("count", 1))
    if seen:
        nations = {s.get("nation") for s in obs.sightings if s.get("province") == province}
        return from_counts(seen, book, basis=BASIS_SIGHTING, province=province,
                           nation=nations.pop() if len(nations) == 1 else None)
    return unknown(province=province)


def _counts_from_belief(row: dict, obs, province: int) -> dict[int, int]:
    """The garrison's visible two lines for `province` (`Observation.garrisons`), which is
    what `belief_indep` is built from; empty when the reader saw none."""
    g = (getattr(obs, "garrisons", None) or {}).get(province) or {}
    return {int(t): int(n) for t, n in g.items()}
