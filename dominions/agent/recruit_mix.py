"""The recruit MIX: what to buy, by role, from what we expect to fight.

User 2026-09-05: "update the mix of recruited troops based on the best mix to conquer the
independents we can see, then the main target player we plan on attacking, then as a mix
against all players based on our plan ... build the best mix we can estimate that matches
our overall nation plan." Before this the economy lane bought ONE type -- the cheapest unit
of the first preferred role -- 12,229 Infantry of Ulm in 2,600 games, while the engine's AI
on the same boards recruited 78% heavy infantry, 13% archers, 5% war dogs, 4% knights and
spread its heavy infantry over four types (arena/bc_diff, 2026-09-05).

Three ingredients, all plain:
1. THREAT PROFILE -- the roles of what we expect to fight, weighted by how soon: the
   garrisons the fog view shows in provinces the campaign names as targets (weight 1),
   other neighbouring garrisons (0.5), sightings of the nation the strategy graph plans to
   attack (1), sightings of every other nation (0.3).
2. COUNTER TABLE -- for each enemy role, the recruit roles that answer it. Rules of thumb
   from the doctrine corpus (pikes hold cavalry and giants; archers thin light and medium
   infantry; heavy infantry breaks archers and holds a line; cavalry runs down archers).
   Written here, in the open, so a person can argue with a line.
3. PRIOR -- the engine AI's own shares (the DAgger anchor): when we can see nothing to
   fight, we buy what the AI buys; as threats come into view they pull the mix.

`allocate` then spends the granted gold by those shares across the roles we can actually
recruit, spreading each role over its two cheapest types so one type never becomes the
whole army.
"""

from __future__ import annotations

import tomllib
from collections import Counter
from pathlib import Path

#: The engine AI's recruit shares over 96 captured games on te_referee_20 (fort-recruitable
#: types only; early and late game within 2 points of each other), 2026-09-05.
AI_PRIOR = {"heavy_infantry": 0.78, "archer": 0.13, "chaff": 0.05, "cavalry": 0.04}

# This is deliberately loaded from a checked-in, nation-keyed catalogue rather than
# applying a weapon preference globally.  The IDs in the catalogue are validated against
# the native gamedata export in tests; an unavailable type is simply omitted at runtime.
_MIX_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "recruit_mix.toml"


def nation_mix_preferences(
    nation_id: int, recruitable=None, *, config_path: str | Path | None = None
) -> dict[str, tuple[int, ...]]:
    """Return the configured ordered unit IDs for one nation, filtered to this pool.

    An empty result is the safe behavior for nations without an explicit native roster
    preference.  Filtering against the actual recruitable pool prevents a stale catalogue
    entry from creating a unit that the current fort cannot buy.
    """
    path = Path(config_path) if config_path is not None else _MIX_CONFIG
    try:
        raw = tomllib.loads(path.read_text())
        row = raw.get("nations", {}).get(str(int(nation_id)), {})
    except (OSError, ValueError, TypeError):
        return {}
    available = {int(uid) for uid, _ in (recruitable or ())}
    out = {}
    for role, spec in (row.get("roles", {}) or {}).items():
        ids = spec.get("units", ()) if isinstance(spec, dict) else spec
        ordered = tuple(int(uid) for uid in ids if not available or int(uid) in available)
        if ordered:
            out[str(role)] = ordered
    return out


#: enemy role -> {recruit role: share}. Roles are the tactics RoleBook's names.
COUNTER = {
    "cavalry": {"heavy_infantry": 0.6, "archer": 0.3, "cavalry": 0.1},
    "giant": {"heavy_infantry": 0.5, "archer": 0.4, "cavalry": 0.1},
    "archer": {"cavalry": 0.4, "heavy_infantry": 0.5, "light_infantry": 0.1},
    "heavy_infantry": {"heavy_infantry": 0.5, "archer": 0.4, "cavalry": 0.1},
    "light_infantry": {"archer": 0.4, "heavy_infantry": 0.4, "cavalry": 0.2},
    "militia": {"archer": 0.4, "heavy_infantry": 0.4, "cavalry": 0.2},
    "chaff": {"archer": 0.5, "heavy_infantry": 0.4, "cavalry": 0.1},
    "undead": {"heavy_infantry": 0.6, "archer": 0.2, "cavalry": 0.2},
    "flier": {"archer": 0.6, "heavy_infantry": 0.4},
    "magic_being": {"heavy_infantry": 0.6, "archer": 0.4},
    "demon": {"heavy_infantry": 0.6, "archer": 0.4},
    "sacred": {"heavy_infantry": 0.5, "archer": 0.3, "cavalry": 0.2},
}
DEFAULT_COUNTER = {"heavy_infantry": 0.6, "archer": 0.3, "cavalry": 0.1}


def threat_profile(obs, ctx, role_of) -> Counter:
    """{enemy role: weight} from what the fog view shows, nearest fights weighted most.
    `role_of(type_id) -> role name`."""
    profile: Counter = Counter()
    store = ctx.features.get("beliefs")
    targets: set[int] = set()
    if store is not None:
        try:
            targets = {
                int(r["province"])
                for r in store.read("belief_campaign", turn=obs.turn)
                if r.get("province") is not None
            }
        except Exception:  # noqa: BLE001 -- no campaign yet is not an error
            targets = set()
    own = {p["province_id"] for p in obs.provinces if p.get("owner") == obs.nation_id}
    neighbours = {
        n for p in obs.provinces if p["province_id"] in own for n in (p.get("neighbours") or [])
    } - own
    for prov, types in (getattr(obs, "garrisons", None) or {}).items():
        w = 1.0 if prov in targets else 0.5 if prov in neighbours else 0.0
        if not w:
            continue
        for t, n in (types or {}).items():
            profile[role_of(int(t))] += w * float(n)
    planned = (ctx.features.get("trajectory") or {}).get("target")
    for s in getattr(obs, "sightings", None) or []:
        nation = s.get("nation")
        if nation in (None, obs.nation_id, 0):
            continue
        w = 1.0 if nation == planned else 0.3
        profile[role_of(int(s["type_id"]))] += w * float(s.get("count") or 1)
    return profile


def target_shares(
    profile: Counter,
    recruitable_roles: set[str],
    prior: dict | None = None,
    prior_weight: float = 0.5,
) -> dict[str, float]:
    """Recruit shares over the roles we can buy: the counter table applied to the threat
    profile, blended with the prior. Roles nobody can recruit are dropped and the rest
    renormalised; an empty profile is the prior alone."""
    prior = dict(prior or AI_PRIOR)
    wanted: Counter = Counter()
    total = sum(profile.values())
    if total > 0:
        for enemy_role, weight in profile.items():
            for role, share in COUNTER.get(enemy_role, DEFAULT_COUNTER).items():
                wanted[role] += (weight / total) * share
        blend = {
            r: (1 - prior_weight) * wanted.get(r, 0.0) + prior_weight * prior.get(r, 0.0)
            for r in set(wanted) | set(prior)
        }
    else:
        blend = prior
    usable = {r: v for r, v in blend.items() if r in recruitable_roles and v > 0}
    norm = sum(usable.values())
    return {r: v / norm for r, v in usable.items()} if norm else {}


def allocate(
    gold: float,
    recruitable: list,
    roles: dict,
    shares: dict[str, float],
    room: int,
    types_per_role: int | None = None,
    start: int = 0,
    value: dict[int, float] | None = None,
    caps: dict[str, float] | None = None,
    costs: dict[int, dict[str, float]] | None = None,
    existing_value: dict[str, float] | None = None,
    preferred_types: dict[str, tuple[int, ...]] | None = None,
    marginal_value_gate: bool = False,
) -> list[tuple[int, int, float]]:
    """[(unit_id, quantity, cost)] spending `gold` by `shares`, one unit at a time: each unit
    goes to the role furthest below its share, and to that role's next type in rotation (all
    its recruitable types by default -- user 2026-09-05; `types_per_role` caps to the cheapest
    few; `start` turns the rotation so a small room still covers every type over the turns).
    Never past `room` units or `gold`. A role too dear for what is left is skipped, and the
    rest is still spent on the others (smoke 2026-09-05: six heavy types at 1 each starved the
    rest, then the remainder rule dumped seven crossbows). `caps` bounds the OTHER currencies a
    province can deliver in a turn -- resources and recruit points (`costs` per type, from
    `unit_costs`); a unit that does not fit what is left of any of them is skipped (user
    2026-09-05: "check all resources, gold, recruitment points etc. to not over run")."""
    left_other = {k: float(v) for k, v in (caps or {}).items()}
    other = costs or {}

    def fits(uid: int, cost: float, left_gold: float) -> bool:
        if cost > left_gold:
            return False
        c = other.get(uid) or {}
        return all(float(c.get(k, 0.0)) <= v for k, v in left_other.items())

    by_role: dict[str, list] = {}
    for uid, cost in recruitable:
        if cost and cost > 0:
            uid = int(uid)
            cost = float(cost)
            # ``value`` is an observation-backed composite troop value when
            # supplied by the caller.  A known non-positive marginal return is
            # a hard stop for that type: otherwise a role rotation can spend
            # the remaining gold on units already shown to be worth less than
            # their native gold price.  Missing values remain eligible so an
            # unknown unit is not silently treated as worthless.
            observed = marginal_value_gate and value is not None and uid in value
            if observed:
                try:
                    observed_value = float(value[uid])
                    margin = observed_value - cost
                except (TypeError, ValueError):
                    margin = None
                if margin is not None and margin <= 0:
                    continue
            by_role.setdefault(roles.get(uid, "unknown"), []).append((uid, cost))
    preference = {
        str(role): {int(uid): rank for rank, uid in enumerate(ids)}
        for role, ids in (preferred_types or {}).items()
    }

    def pool_order(role, pool):
        ranks = preference.get(role, {})
        # Explicit native preference determines the rotation order.  Unlisted types remain
        # available after it, ordered by actual gold cost; no currency or capacity is bypassed.
        ordered = sorted(pool, key=lambda t: (0, ranks[t[0]]) if t[0] in ranks else (1, t[1], t[0]))
        # A mere reorder leaves long rotations equally weighted. Give preferred
        # variants a second turn in each cycle while retaining other options.
        return ordered + [entry for entry in ordered if entry[0] in ranks]

    pools = {
        r: pool_order(r, p)[: types_per_role or None]
        for r, p in by_role.items()
        if shares.get(r, 0) > 0
    }
    if not pools:
        return []
    total_share = sum(shares[r] for r in pools) or 1.0
    # shares are of SPEND in composite value (gold + resources + ...; `value`), not of unit
    # count: a 48-point Black Knight is not one 24-point infantryman (2026-09-05, 9 knights
    # and 9 destriers hogged a resource-capped queue while the AI fielded 119 troops)
    val = value or {}
    bought: dict[int, int] = {}
    per_role: dict[str, float] = {
        r: max(0.0, float((existing_value or {}).get(r, 0.0))) for r in pools
    }
    turn: dict[str, int] = {r: start % len(p) for r, p in pools.items()}
    left_gold, left = float(gold), max(0, room)
    while left > 0:
        n = sum(per_role.values()) or 1.0
        # the role furthest below its share, among those that can still afford a unit
        cands = [
            (shares[r] / total_share - per_role[r] / n, r)
            for r, p in pools.items()
            if any(fits(u, c, left_gold) for u, c in p)
        ]
        if not cands:
            break
        _, role = max(cands)
        pool = pools[role]
        for k in range(len(pool)):
            uid, cost = pool[(turn[role] + k) % len(pool)]
            if fits(uid, cost, left_gold):
                turn[role] = (turn[role] + k + 1) % len(pool)
                break
        bought[uid] = bought.get(uid, 0) + 1
        per_role[role] += float(val.get(uid, cost))
        left_gold -= cost
        for k in left_other:
            left_other[k] -= float((other.get(uid) or {}).get(k, 0.0))
        left -= 1
    costs = {uid: cost for p in pools.values() for uid, cost in p}
    return [(uid, q, costs[uid]) for uid, q in bought.items()]


# -- the composite cost: what a unit is WORTH in every currency at once ---------------------------
#: One gold-equivalent per unit of each currency (user 2026-09-05: "a composite score that
#: measures troop strength as a combination of cost in gems, gold, resources and recruit
#: points"). The weights are a LEVER for the loop; the defaults are the rule-of-thumb rates
#: (a gem trades near 15 gold in most games; resources and recruit points are a turn's
#: production, priced at half a gold so a resource-heavy unit is dearer, not free).
COST_WEIGHTS = {
    "gold": 1.0,
    "resources": 0.5,
    "rp": 0.5,
    "gems": 15.0,
    "cp": 30.0,
}  # cp: a commander point, one per fort per turn
_COST_FLAG = 10000
_COSTS: dict[str, dict[int, dict[str, float]]] = {}


def unit_costs(gamedata_db) -> dict[int, dict[str, float]]:
    """{type_id: {gold, resources, rp, gems}} for every unit type in the game database, read
    once per path. Gold uses the shared recruitment pricing decoder, including verified
    client overrides (basecost is not itself a price); resources are the worn armour plus
    the weapons' `rcost` (the engine's own rule); recruit points are `rpcost` when it is a real
    number and 1 otherwise; gems are 0 for a recruited unit -- a summon's gem price is its
    spell's, priced when the summoner lane exists."""
    key = str(gamedata_db)
    if key in _COSTS:
        return _COSTS[key]
    import sqlite3

    from dominions.agent.tactics.pricing import gold_costs

    prices = gold_costs(gamedata_db)
    from dominions.formats.decode_2h import leader_types_from_db

    leaders = leader_types_from_db(
        gamedata_db
    )  # a commander spends the fort's scarce commander point
    con = sqlite3.connect(key)
    try:
        weapons = {
            int(i): float(r or 0)
            for i, r in con.execute("SELECT id, rcost FROM weapons")
            if i is not None
        }
        armours = {
            int(i): float(r or 0)
            for i, r in con.execute("SELECT id, rcost FROM armors")
            if i is not None
        }
        out: dict[int, dict[str, float]] = {}
        cols = (
            "id, basecost, rpcost, "
            + ", ".join(f"wpn{i}" for i in range(1, 8))
            + ", "
            + ", ".join(f"armor{i}" for i in range(1, 5))
        )
        for row in con.execute(f"SELECT {cols} FROM BaseU"):
            try:
                tid = int(row[0])
            except (TypeError, ValueError):
                continue
            gold = float(prices.get(tid, 0))
            rp = float(row[2] or 0)
            rp = rp if 0 < rp < _COST_FLAG else 1.0
            res = sum(weapons.get(int(w), 0.0) for w in row[3:10] if w) + sum(
                armours.get(int(a), 0.0) for a in row[10:14] if a
            )
            out[tid] = {
                "gold": gold,
                "resources": res,
                "rp": rp,
                "gems": 0.0,
                "cp": 1.0 if tid in leaders else 0.0,
            }
    finally:
        con.close()
    _COSTS[key] = out
    return out


def composite(cost: dict[str, float], weights: dict[str, float] | None = None) -> float:
    """One number in gold-equivalents for a unit's full price."""
    w = weights or COST_WEIGHTS
    return sum(float(cost.get(k, 0.0)) * w.get(k, 0.0) for k in w)


def army_value(
    counts: dict[int, int],
    costs: dict[int, dict[str, float]],
    weights: dict[str, float] | None = None,
) -> float:
    """Composite value of `{type_id: n}` -- the troop-strength score, a cost view of an army."""
    return sum(n * composite(costs.get(int(t), {}), weights) for t, n in counts.items())


# -- the WIDER pool: province recruits and summons ------------------------------------------------
def province_recruits(
    obs,
    store,
    role_of,
    prices: dict[int, int],
    commander_types: set[int],
    *,
    mount_types: set[int] | frozenset[int] = frozenset(),
    verified_menus: dict | None = None,
    pending_sites: dict | None = None,
    national_troops=(),
    independent_lines=None,
) -> dict[int, list[tuple[int, int]]]:
    """{province_id: [(unit_id, gold)]} -- what each province we own besides the capital can
    recruit: the troop types its independent garrison showed before we took it (the province's
    people ARE its recruits), as the belief store remembers them (`belief_indep.lines`)."""
    import json

    out: dict[int, list[tuple[int, int]]] = {}
    if (
        store is None
        and not verified_menus
        and not pending_sites
        and not national_troops
        and not independent_lines
    ):
        return out
    for p in getattr(obs, "provinces", []) or []:
        pid = p.get("province_id")
        if p.get("owner") != obs.nation_id or p.get("untagged") or pid is None:
            continue
        if pid in (verified_menus or {}):
            out[int(pid)] = [
                (t, int(prices[t]))
                for t in sorted(verified_menus[pid])
                if t in prices and t not in commander_types and t not in mount_types
            ]
            continue
        # A surviving native queue is another observed candidate source. It is
        # repriced and competes in the ordinary allocation, never auto-submitted.
        pending = (pending_sites or {}).get(pid, {}).get("troop_types", ())
        row = (
            store.latest("belief_indep", province=pid)
            if store is not None and independent_lines is None
            else None
        )
        try:
            lines = {
                int(t): int(n) for t, n in json.loads((row or {}).get("lines") or "{}").items()
            }
        except (TypeError, ValueError, AttributeError):
            lines = {}
        if independent_lines is not None:
            lines = dict(independent_lines.get(pid) or {})
        from dominions.agent.tactics import poptypes

        roster = poptypes.roster_for(lines)
        national = (
            set(national_troops)
            if p.get("has_fort") is True
            and not p.get("under_siege")
            and not p.get("recruitment_blocked")
            else set()
        )
        types = sorted(set(lines) | set(poptypes.troops_of(roster)) | set(pending) | national)
        pool = [
            (t, int(prices[t]))
            for t in types
            if t in prices
            and t not in commander_types
            and t not in mount_types
            and role_of(t) not in ("unknown", "commander", "mage", "priest")
        ]
        if pool:
            out[int(pid)] = pool
    return out


def province_commanders(
    obs, store, prices: dict[int, int], *, independent_lines=None
) -> dict[int, list[tuple[int, int]]]:
    """{province_id: [(commander_type, gold)]} -- the VERIFIED commander types a conquered
    province of ours recruits (agent/tactics/poptypes.py); a leader made on the spot."""
    import json

    out: dict[int, list[tuple[int, int]]] = {}
    if store is None and independent_lines is None:
        return out
    from dominions.agent.tactics import poptypes

    for p in getattr(obs, "provinces", []) or []:
        pid = p.get("province_id")
        if p.get("owner") != obs.nation_id or p.get("untagged") or pid is None:
            continue
        row = store.latest("belief_indep", province=pid) if independent_lines is None else {}
        if not row and independent_lines is None:
            continue
        try:
            lines = {int(t): int(n) for t, n in json.loads(row.get("lines") or "{}").items()}
        except (TypeError, ValueError, AttributeError):
            continue
        if independent_lines is not None:
            lines = dict(independent_lines.get(pid) or {})
        cmds = [
            (t, int(prices[t]))
            for t in poptypes.commanders_of(poptypes.roster_for(lines))
            if t in prices
        ]
        if cmds:
            out[int(pid)] = cmds
    return out


#: Dom6 research: cumulative points to reach each level of one school (level 1..9).
#: A rule-of-thumb table, NOT measured against the engine -- summons are scored from it, never
#: ordered from it until the .trn's per-school research is decoded and a ritual writer exists.
RESEARCH_COST = (0, 40, 110, 210, 340, 500, 690, 910, 1160, 1440)
_PATH_INDEX = {0: "F", 1: "A", 2: "W", 3: "E", 4: "S", 5: "D", 6: "N", 7: "G", 8: "B"}
SUMMON_EFFECTS = {1: "troops", 21: "commander"}


def summonable(gamedata_db, paths: dict[str, int], research: dict[int, int]) -> list[dict]:
    """Path/research-matched summon candidates, not complete casting authorization.

    National restrictions are attached for summon_candidates to filter. Missing attribute
    metadata is unknown; gems, effective paths and other ritual conditions remain unchecked.
    """
    import sqlite3

    con = sqlite3.connect(str(gamedata_db))
    try:
        if not con.execute(
            "SELECT name FROM sqlite_master WHERE name = 'effects_spells'"
        ).fetchone():
            return []
        names = {
            int(i): n for i, n in con.execute("SELECT id, name FROM BaseU") if i not in (None, "")
        }
        restrictions = None
        if con.execute(
            "SELECT name FROM sqlite_master WHERE name = 'attributes_by_spell'"
        ).fetchone():
            restrictions = {}
            # Inspector attribute 278 is #restricted (one row per permitted nation).
            for spell, nation in con.execute(
                "SELECT spell_number, raw_value FROM attributes_by_spell WHERE CAST(attribute AS INTEGER) = 278"
            ):
                restrictions.setdefault(str(spell), []).append(_n_int(nation))
        out = []
        q = (
            "SELECT s.id, s.name, s.school, s.researchlevel, s.path1, s.pathlevel1, s.gemcost, s.effects_count, s.path2, s.pathlevel2, "
            "e.effect_number, e.raw_argument FROM spells s JOIN effects_spells e ON e.record_id = s.effect_record_id "
            "WHERE e.ritual = '1'"
        )
        for sid, name, school, lvl, path, plvl, gems, dmg, path2, plvl2, eff, arg in con.execute(q):
            eff = _n_int(eff)
            if eff not in SUMMON_EFFECTS:
                continue
            unit = _n_int(arg)
            school, lvl, path, plvl = _n_int(school), _n_int(lvl), _n_int(path), _n_int(plvl)
            if unit not in names or school < 0 or path not in _PATH_INDEX:
                continue
            letter = _PATH_INDEX[path]
            if paths.get(letter, 0) < plvl or research.get(school, -1) < lvl:
                continue
            secondary, secondary_level = _n_int(path2), _n_int(plvl2)
            if secondary_level > 0 and (
                secondary not in _PATH_INDEX
                or paths.get(_PATH_INDEX[secondary], 0) < secondary_level
            ):
                continue
            # `effects_count` is the number summoned; its hundreds/thousands digits encode a
            # per-extra-path-level bonus (Cyclops Tribe 505, Summon Animals 2026) -- base count only
            count = _n_int(dmg) % 100 if _n_int(dmg) >= 100 else max(1, _n_int(dmg))
            out.append(
                {
                    "spell": sid,
                    "name": name,
                    "school": school,
                    "level": lvl,
                    "path": letter,
                    "path_level": plvl,
                    "gems": _n_int(gems) % 1000 if _n_int(gems) else 0,
                    "unit": unit,
                    "unit_name": names[unit],
                    "count": count,
                    "kind": SUMMON_EFFECTS[eff],
                    "restricted_nations": None
                    if restrictions is None
                    else restrictions.get(str(sid), []),
                }
            )
        return out
    finally:
        con.close()


def summon_candidates(gamedata_db, mage_paths, research, *, nation=None):
    """Keep single-caster path evidence attached to deduplicated planning candidates."""
    candidates = {}
    if research:
        for cid, paths in mage_paths:
            for candidate in summonable(gamedata_db, paths, research):
                allowed = candidate["restricted_nations"]
                access = None
                if allowed is not None:
                    if not allowed:
                        access = True
                    elif all(n > 0 for n in allowed) and type(nation) is int and nation > 0:
                        access = nation in allowed
                if access is False:
                    continue
                row = candidates.setdefault(
                    candidate["spell"],
                    {**candidate, "national_access": access, "candidate_commanders": []},
                )
                if cid not in row["candidate_commanders"]:
                    row["candidate_commanders"].append(cid)
    return list(candidates.values())


def _n_int(v) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return -1


# -- the mix under the SCORING CONTRACT (agent/value.py) ----------------------------------------
def army_shares(obs, roles: dict) -> dict[str, float]:
    """The roles of the army we already field, as shares of its heads."""
    counts: dict[str, int] = {}
    for u in getattr(obs, "units", []) or []:
        if u.get("nation") == obs.nation_id and not u.get("is_commander"):
            r = roles.get(u.get("type_id"), "unknown")
            counts[r] = counts.get(r, 0) + 1
    n = sum(counts.values()) or 1
    return {r: c / n for r, c in counts.items()}


def fit(role: str, shares: dict[str, float], have: dict[str, float]) -> float:
    """How much the plan still wants this role: target share minus fielded share, in [-1, 1].
    Positive = the mix is short of it; negative = we already field more than the plan asks."""
    return max(-1.0, min(1.0, float(shares.get(role, 0.0)) - float(have.get(role, 0.0))))


def valuation_for(
    ctx,
    uid: int,
    quantity: int,
    gold: float,
    role: str,
    shares: dict[str, float],
    have: dict[str, float],
    turns: int = 1,
):
    """The contract's price tag for `quantity` x `uid`: the army gold they add (their composite
    cost, which is what the standing counts them at), scaled by how much the plan wants the
    role, minus the gold paid. Kind `force`; lands next turn."""
    from dominions.agent import value as V

    comp = V.unit_value(ctx, uid, default=float(gold))
    f = fit(role, shares, have)
    worth = quantity * comp * (1.0 + f)
    spend = quantity * float(gold)
    return V.value(
        ctx,
        worth - spend,
        "force",
        f"{quantity} x {uid} ({role}): army gold {worth:.0f} at composite {comp:.0f} x (1 + fit {f:+.2f}) "
        f"minus {spend:.0f} gold paid",
        turns=turns,
    )


def leader_valuation(
    ctx,
    uid: int,
    quantity: int,
    gold: float,
    unled: int,
    leadership: int,
    mean_troop: float,
    turns: int = 1,
):
    """A commander's price tag: the troops it will lead (up to its leadership, from those under
    nobody), at the mean troop composite, minus the gold paid. Kind `leader`."""
    from dominions.agent import value as V

    leads = min(int(unled), int(leadership) * quantity)
    worth = leads * float(mean_troop)
    spend = quantity * float(gold)
    return V.value(
        ctx,
        worth - spend,
        "leader",
        f"{quantity} x {uid}: leads {leads} of {unled} unled troops at {mean_troop:.0f} each, minus {spend:.0f} gold paid",
        turns=turns,
    )


def include_local_commanders(national_types, province_menus):
    """Classify commanders from verified local menus without inferring availability."""
    return set(national_types) | {tid for menu in province_menus.values() for tid, _ in menu}


def affordable_room(gold, recruitable):
    """Gold-derived iteration bound; provincial resource/RP checks remain in allocate."""
    positive = [float(cost) for _, cost in recruitable if float(cost) > 0]
    return max(0, int(float(gold) // min(positive))) if positive else 0
