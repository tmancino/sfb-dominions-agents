"""Standing strategy-graph entry: forge the ONE item that closes a known path gate.

Plain English.  Some objectives are not blocked by research, gems or armies.
They are blocked by a single magic level.  Our pretender stands at Earth 4;
every catalogued global enchantment in ``configs/global_rituals.yaml`` needs
Earth 5 or 6.  One pair of Earth Boots (+1 Earth, Construction 5, forgeable by
any Earth-2 Master Smith) turns "none of them" into "three of them".

Before this module that object was bought only as a side effect of a
spell-specific battlefield trigger (``booster_pipeline.bootstrap_target_spell``,
which wants the target spell already researched AND living troops standing next
to the caster AND the ritual's own gems in the bank).  In the finished
125-turn game ``v12-round8/g003`` that trigger never armed -- Conjuration
stopped at 7, one level below Contact Iron Angel -- so the boots were never
forged once, the god sat at Earth 4 for the whole game, and every Earth-5
global stayed unreachable.  In its sister game ``g002`` the same trigger did
arm, at turn 87 of 113, and the boots were forged.  That is luck, not a plan.

What this module adds is a DECLARED, standing entry, in the same declarative
shape as ``configs/global_rituals.yaml`` and ``configs/combatant_packages.yaml``:

    for any own caster who is exactly ONE catalogued booster item short of the
    path requirement of a catalogued, reachable objective, acquiring that item
    is a standing high priority, offered a mage and gems before ordinary
    research equipment bids for them.

It is discovered, not hardcoded.  The gate, the item's path bonus, its gem
quote, its construction level and its slot compatibility are all reread from
the installed database every turn; the config only bounds which items are
searched and how far ahead of current research an objective still counts.

The price underneath stays real and refusable.  A closure is worth a declared
share of the priced benefit of the best objective it unlocks (``global_rituals
.derive_demand``, the same figure the global selector itself spends against),
less the real forge quote at the current marginal gem price, less the forger's
foregone research turn.  A closure that does not clear that price is refused,
and the refusal says so.  The standing priority decides WHO BIDS FIRST; it
never decides that an unprofitable purchase happens anyway.
"""
from __future__ import annotations

import math
import sqlite3
from pathlib import Path

from dominions.agent.types import ProposedOrder

_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "gate_closing_items.yaml"
_PATHS = "FAWESDNGB"


def policy(config_path=None) -> dict:
    """The declared standing-priority contract.  Malformed policy is refused loudly."""
    from omegaconf import OmegaConf
    data = OmegaConf.to_container(OmegaConf.load(config_path or _CONFIG), resolve=True)
    if not isinstance(data, dict):
        raise ValueError("gate-closing policy must be a mapping")
    for key in ("research_lookahead_levels", "unlock_credit_fraction",
                "research_gold", "gem_gold"):
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"gate-closing policy needs a finite {key}")
    if not 0 < data["unlock_credit_fraction"] <= 1:
        raise ValueError("unlock_credit_fraction must lie in (0, 1]")
    if data["research_lookahead_levels"] < 0:
        raise ValueError("research_lookahead_levels must not be negative")
    items = data.get("booster_items")
    if not isinstance(items, (list, tuple)) or not items:
        raise ValueError("gate-closing policy needs at least one candidate booster item")
    data["booster_items"] = [int(i) for i in items]
    data["enabled"] = bool(data.get("enabled", True))
    data["standing_priority"] = bool(data.get("standing_priority", True))
    return data


def objectives(gamedata_db, *, config_path=None) -> list[dict]:
    """Every catalogued objective whose gate is a PATH requirement, read from gamedata.

    Two catalogues are read, neither of them invented here: the global
    enchantments in ``configs/global_rituals.yaml`` (validated field-by-field
    against the installed spell rows) and the booster milestones in
    ``configs/booster_chain.yaml``.  A catalogue row whose native spell row is
    missing or contradicts the declaration is dropped by the validator rather
    than trusted.
    """
    from dominions.agent.booster_chain import _milestone_catalog, _spell_rule
    from dominions.agent.global_rituals import validate_catalog

    result: dict[int, dict] = {}
    for spec in validate_catalog(gamedata_db):
        spell = _spell_rule(gamedata_db, int(spec["spell_id"]))
        if spell is None or not spell["requirements"]:
            continue
        result[int(spec["spell_id"])] = {
            "spell_id": int(spec["spell_id"]), "name": spell["name"],
            "school": int(spell["school"]), "research": int(spell["researchlevel"]),
            "requirements": dict(spell["requirements"]),
            "gem_cost": int(spell["gemcost"] or 0), "catalogue": "global_rituals"}
    for name, entry in _milestone_catalog().items():
        spell = _spell_rule(gamedata_db, int(entry["spell_id"]))
        if spell is None or not spell["requirements"] or int(spell["id"]) in result:
            continue
        result[int(spell["id"])] = {
            "spell_id": int(spell["id"]), "name": spell["name"],
            "school": int(spell["school"]), "research": int(spell["researchlevel"]),
            "requirements": dict(spell["requirements"]),
            "gem_cost": int(spell["gemcost"] or 0),
            "catalogue": f"booster_chain:{name}"}
    return [result[key] for key in sorted(result)]


def _item_paths(gamedata_db, item_id):
    """The BaseI path-bonus columns of one item, or None when the row is unreadable."""
    with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        row = con.execute(
            "SELECT name, F,A,W,E,S,D,N,G,B FROM BaseI WHERE id=?", (str(int(item_id)),)
        ).fetchone()
    if row is None:
        return None
    return str(row["name"]), {p: int(row[p] or 0) for p in _PATHS}


def _research_levels(obs):
    state = getattr(obs, "nation_state", None) or {}
    research = state.get("research_levels") or {}
    if research.get("turn") != getattr(obs, "turn", None):
        return None
    levels = research.get("levels") or {}
    return {int(k): int(v) for k, v in levels.items()
            if str(k).lstrip("-").isdigit() and isinstance(v, (int, float))}


def _refuse(refusals, reason, **detail):
    if refusals is not None:
        refusals.append({"reason": reason, **detail})
    return None


def candidates(obs, ctx, orders, *, gamedata_db, demand=None, gem_price=None,
               config_path=None, refusals=None) -> list[dict]:
    """Priced, immediately executable path-gate closures, best net gain first.

    Each returned record follows the ``replaces``/``order``/``net_gain``/``basis``
    contract the magic lane already merges from every other investment
    portfolio, so nothing downstream needs a special case.
    """
    from dominions.agent.booster_chain import _current_casters
    from dominions.agent.gem_investment import current_path_price
    from dominions.agent.global_rituals import derive_demand
    from dominions.formats.equipment_slots import slots
    from dominions.formats.generic_forge_quote import item_rule
    from dominions.formats.generic_forge_quote import quote as forge_quote
    from omegaconf import OmegaConf

    rules = policy(config_path)
    if not rules["enabled"]:
        return []
    if obs is None or not gamedata_db or not isinstance(orders, (list, tuple)):
        _refuse(refusals, "current observation, database or orders unavailable")
        return []
    levels = _research_levels(obs)
    if levels is None:
        _refuse(refusals, "current research evidence unavailable")
        return []
    state = obs.nation_state or {}
    treasury = state.get("item_treasury") or {}
    if treasury.get("turn") != obs.turn or not isinstance(treasury.get("items"), list):
        _refuse(refusals, "current item treasury unavailable")
        return []
    stock = dict(state.get("gem_stock_by_path") or {})
    investment_config = OmegaConf.to_container(OmegaConf.load(
        Path(__file__).resolve().parents[1] / "configs/ritual_investments.yaml"), resolve=True)
    if gem_price is None:
        gem_price = float(rules["gem_gold"])

    # The unlocked objective's OWN priced benefit, from the selector that would
    # actually spend it.  An objective nothing prices is refused, not guessed.
    priced = demand if demand is not None else derive_demand(
        obs, ctx, orders=list(orders), gem_price=gem_price)
    priced = priced if isinstance(priced, dict) else {}

    research_orders = {o.commander_iid: o for o in orders
                       if o.method == "set_map_order" and o.args.get("order_code") == 4}
    claimed_items = [int(o.args["item_id"]) for o in orders
                     if o.method in {"equip_commander_item", "equip_research_item"}
                     and o.args.get("item_id") is not None]
    available = list(treasury["items"])
    for item in claimed_items:
        if item in available:
            available.remove(item)

    casters = _current_casters(obs, gamedata_db)
    if not casters:
        _refuse(refusals, "no living own current laboratory caster")
        return []
    catalogue = objectives(gamedata_db, config_path=config_path)
    lookahead = int(rules["research_lookahead_levels"])
    reachable = []
    for objective in catalogue:
        current = levels.get(objective["school"], -1)
        if current < 0:
            _refuse(refusals, "school level not decoded", spell_id=objective["spell_id"])
            continue
        if current + lookahead < objective["research"]:
            _refuse(refusals, "objective research out of declared lookahead",
                    spell_id=objective["spell_id"], school_level=current,
                    needs=objective["research"], lookahead=lookahead)
            continue
        benefit = (priced.get(objective["spell_id"]) or {}).get("benefit_gold")
        if not isinstance(benefit, (int, float)) or isinstance(benefit, bool) or benefit <= 0:
            _refuse(refusals, "objective has no current priced benefit",
                    spell_id=objective["spell_id"])
            continue
        # A gate whose objective is still N research levels away only starts
        # paying when that research lands, so the credit is divided by 1 + N.
        # Measured on the two finished v12-round8 games: the turn Earth Boots
        # first become forgeable (Construction 5; turn 50 in g002, turn 46 in
        # g003) the nation stands at Enchantment 1, five levels short of Riches
        # from Beneath -- so a near-sighted window never sees the one priced
        # Earth-5 objective while the prerequisite is first affordable, and an
        # undiscounted one would pay for it as if it were already cast.
        levels_short = max(0, objective["research"] - current)
        reachable.append({**objective, "benefit_gold": float(benefit),
                          "levels_short": levels_short,
                          "discounted_gold": float(benefit) / (1.0 + levels_short),
                          "benefit_basis": (priced.get(objective["spell_id"]) or {}).get("basis")})
    if not reachable:
        return []

    out = []
    for recipient in casters:
        worn = (recipient.get("inventory") or {}).get("items_by_slot") or {}
        open_gates = [o for o in reachable
                      if not all(recipient["paths"].get(p, 0) >= level
                                 for p, level in o["requirements"].items())]
        if not open_gates:
            continue
        for item_id in rules["booster_items"]:
            if item_id in {int(v) for v in worn.values()}:
                continue
            record = _item_paths(gamedata_db, item_id)
            if record is None:
                _refuse(refusals, "candidate booster item absent from gamedata", item_id=item_id)
                continue
            item_name, bonuses = record
            # A booster works only on a path the wearer ALREADY holds at least
            # one level in (dom6manual, "Empowerment"); this is the same rule
            # effective_magic_paths applies to worn gear.
            credited = {p: b for p, b in bonuses.items()
                        if b and recipient["paths"].get(p, 0) >= 1}
            if not credited:
                continue
            after = dict(recipient["paths"])
            for path, bonus in credited.items():
                after[path] = after.get(path, 0) + bonus
            closed = [o for o in open_gates
                      if all(after.get(p, 0) >= level for p, level in o["requirements"].items())]
            if not closed:
                continue
            try:
                rule = item_rule(gamedata_db, item_id, nation=obs.nation_id)
                free = slots(gamedata_db, item_id, recipient.get("type_id"), worn)
            except (OSError, ValueError, sqlite3.Error) as exc:
                _refuse(refusals, f"item rule or slot unavailable: {exc}", item_id=item_id)
                continue
            if not rule.get("standard") or not free:
                _refuse(refusals, "item is not a standard forgeable with a free slot",
                        item_id=item_id, recipient=recipient["id"])
                continue
            # Every objective this ONE item opens counts, each at its own
            # research-distance discount.  Taking only the best understated a
            # booster that opens four catalogued rituals at once; the distance
            # discount keeps the total conservative, and each objective still
            # has to pay its own gems, caster turn and world slot when cast.
            best = max(closed, key=lambda o: o["discounted_gold"])
            gross = float(rules["unlock_credit_fraction"]) * sum(
                o["discounted_gold"] for o in closed)

            if item_id in available:
                # Free parallel action: the treasury already holds it.
                order = ProposedOrder("equip_commander_item", recipient["id"],
                                      {"item_id": int(item_id), "slot": int(free[0])})
                payment, forger, foregone = {}, recipient["id"], 0.0
                prior = None
                stage = "equip"
            else:
                if int(rule.get("construction", 99)) > levels.get(3, -1):
                    _refuse(refusals, "construction research below the item's level",
                            item_id=item_id, needs=rule.get("construction"))
                    continue
                forger, payment, prior = None, None, None
                for caster in sorted(casters, key=lambda c: (sum(c["paths"].values()), c["id"])):
                    if caster["id"] not in research_orders:
                        continue
                    payment_quote = forge_quote(rule, research_levels=levels,
                                                caster_paths=caster["paths"],
                                                gem_stock=stock,
                                                forge_bonus=caster["forge_bonus"])
                    if not payment_quote.get("eligible"):
                        continue
                    # ``quote`` already returns gem-name keys ('earth', ...) and
                    # refuses an unaffordable quote, so this is a second, explicit
                    # ledger check against the caller's working stock.
                    costs = {str(p): int(n) for p, n in payment_quote["costs_by_path"].items()}
                    if any(stock.get(p, 0) < n for p, n in costs.items()):
                        continue
                    forger, payment = caster, costs
                    prior = research_orders[caster["id"]]
                    break
                if forger is None:
                    _refuse(refusals, "no current research-order caster can forge and afford it",
                            item_id=item_id, recipient=recipient["id"])
                    continue
                order = ProposedOrder("forge_item", forger["id"], {"item_id": int(item_id)})
                foregone = _research_points(obs, forger) * float(rules["research_gold"])
                forger = forger["id"]
                stage = "forge"
            # The caller's live marginal gem price leads; the declared policy
            # figure is only the fallback when no caller supplies one.
            gem_opportunity = sum(
                amount * current_path_price(state, path, float(gem_price), investment_config)
                for path, amount in (payment or {}).items())
            net = gross - gem_opportunity - foregone
            if net <= 0:
                _refuse(refusals, "gate closure does not clear its own price",
                        item_id=item_id, recipient=recipient["id"], net_gain=net)
                continue
            out.append({
                "replaces": prior, "order": order, "net_gain": net,
                "basis": {
                    "pipeline": "gate_closing_items", "stage": stage,
                    "standing_priority": rules["standing_priority"],
                    "item_id": int(item_id), "item_name": item_name,
                    "recipient_iid": recipient["id"], "forger_iid": forger,
                    "path_bonuses_credited": credited,
                    "paths_before": dict(recipient["paths"]), "paths_after": after,
                    "gate_closed": {"spell_id": best["spell_id"], "name": best["name"],
                                    "requirements": best["requirements"],
                                    "catalogue": best["catalogue"],
                                    "benefit_gold": best["benefit_gold"],
                                    "levels_short": best["levels_short"],
                                    "discounted_gold": best["discounted_gold"],
                                    "benefit_basis": best["benefit_basis"]},
                    "also_unlocked": [{"spell_id": o["spell_id"], "name": o["name"],
                                       "levels_short": o["levels_short"],
                                       "discounted_gold": o["discounted_gold"]}
                                      for o in closed if o is not best],
                    "unlock_credit_fraction": float(rules["unlock_credit_fraction"]),
                    "gross_unlock_gold": gross,
                    "costs_by_path": dict(payment or {}),
                    "gem_opportunity": gem_opportunity,
                    "foregone_research": foregone,
                    "selection": "declared standing gate-closure priority; net gain still "
                                 "priced against the unlocked objective's own benefit",
                    "valuation_basis": "every catalogued objective this one item opens, each "
                                       "discounted by 1 + its remaining research levels, times the "
                                       "declared credit share, less the current forge quote at the "
                                       "marginal gem price and the forger's foregone research turn",
                }})
    return sorted(out, key=lambda row: (-row["net_gain"], row["basis"]["item_id"]))


def _research_points(obs, caster):
    """The forger's own current research output, the same figure the magic lane uses."""
    unit = next((u for u in obs.units
                 if u.get("instance_id") == caster["id"]), {}) or {}
    innate = unit.get("research_bonus") or 0
    return max(1, 5 + 2 * sum(int(level) for path, level in caster["paths"].items()
                              if path != "H") + int(innate))


def choice(obs, ctx, orders, *, gamedata_db, demand=None, gem_price=None,
           config_path=None, refusals=None):
    """The single best currently executable gate closure, or None."""
    found = candidates(obs, ctx, orders, gamedata_db=gamedata_db, demand=demand,
                       gem_price=gem_price, config_path=config_path, refusals=refusals)
    return found[0] if found else None
