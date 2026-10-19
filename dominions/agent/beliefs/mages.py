"""`MageRoster`: who can cast, what they can cast, and what their turn is worth.

Plain English. A mage gets ONE order a turn, and at least five things want it:

| use | what it buys | what it costs |
|---|---|---|
| research | spells unlock sooner | the mage's turn; needs a laboratory |
| ritual / summon | troops or a commander out of gems | the turn, plus GEMS |
| site search | new gem income, permanently | the turn (and gems for some searches) |
| forge | an item that makes a commander much stronger | the turn, plus gems |
| fight | this battle goes better | the turn, and the mage is at risk |

Nothing in the harness priced that choice, so mages did nothing while the economy lane bought
soldiers. This tracker writes the FACTS the choice needs -- one row per mage per turn -- and
`agent/lanes/magic.MageDecider` does the valuing.

Rows in `belief_mage`: the mage's id, type and name, its magic paths from the gamedata oracle
(`BaseU.F/A/W/E/S/D/N/B`), its province, whether that province has a laboratory (research and
forging need one), whether it is already committed this turn, and its research contribution.
Paths are public rules knowledge about OUR OWN units, never a read of another nation.

OFF THE MAP IS NOT ON THE ROSTER (measured 2026-09-18, v12 round 26 g002, turn 62-80).
A unit record keeps its slot in the .trn after the unit leaves the map -- a pretender that
has not woken yet, and a commander that has been killed. The engine marks that record with
an out-of-range province (`0xFFF9` = 65529) instead of a real one, and the killed god also
carries an impossible hit-point value (65534 against a base of 75). That game's capital fort
was stormed between turn 61 and turn 62 and all sixteen Master Smiths inside it were lost --
a REAL loss, correctly read -- but the dead pretender's leftover record then stood as the
only row in `belief_mage` for nineteen turns, so every consumer (`agent/lanes/magic.py` and
the ten other readers) believed we still held a fourteen-path caster that could never take
an order. Gems piled up and no ritual was cast. A caster we cannot place is not a caster:
`decode_2h.known_province` is the same plausibility rule `trn_commanders` already applies,
and a record it cannot place is left out of the roster.
"""

from __future__ import annotations

import json

#: The nine magic paths, in the gamedata's own column order.
from dominions.agent.beliefs.research_rules import PATHS as PATHS
from dominions.agent.beliefs.research_rules import load_research_rules
from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.perception import Observation


class MageRoster:
    """Tracker: our casters, their paths, and where they stand."""

    name = "mage_roster"
    needs = ("unit.own", "province.owner", "province.lab")

    tables = (
        TableSpec(
            "belief_mage",
            {
                "instance_id": "INTEGER",
                "type_id": "INTEGER",
                "name": "TEXT",
                "province": "INTEGER",
                "paths": "TEXT",
                "total_paths": "INTEGER",
                "has_lab": "INTEGER",
                "research_bonus": "INTEGER",
            },
            key=("instance_id",),
            volatility={"paths": Volatility.FIXED.value, "province": Volatility.FAST.value},
        ),
    )

    def __init__(self, gamedata_db=None):
        self.gamedata_db = gamedata_db
        self._facts: dict[int, dict] | None = None

    def _mage_facts(self) -> dict[int, dict]:
        """`{type_id: {"name":..., "paths": {"E": 2}, "research_bonus": n}}` for every type that
        can lead magic (`magicleader`) or carries a path."""
        if self._facts is not None:
            return self._facts
        self._facts = {}
        if not self.gamedata_db:
            return self._facts
        for uid, fact in load_research_rules(self.gamedata_db).items():
            if fact["is_spellcaster"]:
                self._facts[uid] = {**fact, "research_bonus": fact["research_bonus"] or 0}
        return self._facts

    def update(self, obs: Observation, store: BeliefStore) -> None:
        facts = self._mage_facts()
        if not facts:
            return
        from dominions.agent.siege_reports import current

        reports = current(obs)
        captured = {r['province'] for r in reports if r['phase'] == 'captured'}
        enemy_forts = {r['province'] for r in reports if r['phase'] != 'captured'} - captured
        # Field ownership does not grant access to an unconquered fort's lab.
        labs = {p["province_id"]: bool(p.get("has_lab")) and p['province_id'] not in enemy_forts
                for p in obs.provinces}

        # Perception supplies known capital infrastructure. An absent province
        # is not evidence of ownership or a laboratory (e.g. a traveling mage).
        def in_lab(province):
            return labs.get(province, False)

        from dominions.formats.decode_2h import MAX_PLAUSIBLE_PROVINCE

        def on_map(province) -> bool:
            """The rule `decode_2h.known_province` applies to a record, applied to
            perception's plain row: a province outside the map's range is the engine's
            marker for a unit that is not on the map (unwoken pretender, killed
            commander), not a place a mage can stand."""
            return isinstance(province, int) and 1 <= province <= MAX_PLAUSIBLE_PROVINCE

        rows = []
        for unit in obs.units:
            if unit.get("nation") != obs.nation_id or not unit.get("is_commander"):
                continue
            fact = facts.get(unit.get("type_id"))
            if fact is None:
                continue
            if not on_map(unit.get("province")):
                continue
            # Absolute stored paths include individual randoms, but not equipment
            # boosts. Retain that distinction in provenance; this is not a spell
            # eligibility or effective-path certificate.
            from dominions.formats.stored_magic_paths import PATHS as STORED_PATHS

            paths = dict(fact["paths"])
            basis = "own unit + oracle base paths; individual paths unavailable"
            inventory = unit.get("combat_inventory") or {}
            observed = inventory.get("stored_magic_paths")
            if (inventory.get("known") is True and inventory.get("turn") == obs.turn
                    and isinstance(observed, dict) and set(STORED_PATHS).issubset(observed)
                    and all(type(observed[k]) is int and 0 <= observed[k] <= 255
                            for k in STORED_PATHS)):
                paths.update({k: observed[k] for k in STORED_PATHS})
                basis = "own current stored paths; equipment modifiers excluded"
            rows.append(
                {
                    "turn": obs.turn,
                    "turn_seen": obs.turn,
                    "confidence": 1.0,
                    "basis": basis,
                    "instance_id": unit["instance_id"],
                    "type_id": unit["type_id"],
                    "name": fact["name"],
                    "province": unit.get("province"),
                    "paths": json.dumps(paths),
                    "total_paths": sum(paths.values()),
                    "has_lab": 1 if in_lab(unit.get("province")) else 0,
                    "research_bonus": fact["research_bonus"],
                }
            )
        if rows:
            store.write("belief_mage", rows)
