"""Encode explicit current-turn combatants using the training feature functions.

Enemy records must be declared hypotheses by the caller; this module never reads
resolver data. Initial HP is required because the current checkpoints encode it
without a missingness mask. Supply observed HP or a labeled scenario assumption.
"""
import sqlite3
from copy import deepcopy

from dominions.agent.beliefs.unit_capabilities import profile
from dominions.arena.battle_context_features import encode as battle_context
from dominions.arena.deployment_features import encode as deployment
from dominions.arena.research_features import encode as research
from dominions.arena.spell_slot_features import encode as spell_slots
from dominions.arena.unit_features import encode


class Encoder:
    def __init__(self, gamedata, reference):
        self.gamedata = gamedata
        self.reference = reference
        self.profiles = {}
        self._gamedata_db = None
        self._reference_db = None
        self._base_attribute_cache = {}

    def _connections(self):
        if self._gamedata_db is None:
            self._gamedata_db = sqlite3.connect(
                f'file:{self.gamedata}?mode=ro', uri=True)
        if self._reference_db is None:
            self._reference_db = sqlite3.connect(
                f'file:{self.reference}?mode=ro', uri=True)
        return self._gamedata_db, self._reference_db

    def close(self):
        """Close the encoder's process-local read-only rule connections."""
        for name in ('_gamedata_db', '_reference_db'):
            connection = getattr(self, name)
            if connection is not None:
                connection.close()
                setattr(self, name, None)
        self._base_attribute_cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def node(self, unit, *, side, turn, vocabulary, generated_pd=False,
             commander_setup=None, squad_setup=None, environment=None,
             battle_province=None):
        if unit.get('turn') != turn:
            raise ValueError('current-turn unit or explicit hypothesis required')
        setup = unit.get('combat_setup')
        if setup is not None:
            if not isinstance(setup, dict) or setup.get('turn') != turn:
                raise ValueError('current-turn combat setup required')
            for name, explicit in (('commander', commander_setup), ('squad', squad_setup)):
                supplied = setup.get(name)
                if supplied is not None and not isinstance(supplied, dict):
                    raise ValueError('combat setup descriptor must be a mapping')
                if explicit is not None and supplied is not None and explicit != supplied:
                    raise ValueError('conflicting combat setup sources')
            commander_setup = commander_setup if commander_setup is not None else setup.get('commander')
            squad_setup = squad_setup if squad_setup is not None else setup.get('squad')
        hp = unit.get('current_hp')
        if type(hp) not in (int, float) or hp <= 0:
            raise ValueError('positive observed or explicitly hypothesized initial HP required')
        tid = unit['type_id']
        if tid not in self.profiles:
            self.profiles[tid] = profile(self.reference, tid)
        db, reference_db = self._connections()
        features = encode(unit, db=db, equipment_profile=self.profiles[tid],
                          observation_turn=turn, item_reference_db=reference_db,
                          base_attribute_cache=self._base_attribute_cache)
        features.update({'deployment:' + k: v for k, v in deployment(
            commander=commander_setup, squad=squad_setup).items()})
        spell_rules_required = any(k.startswith('spell_slot:') and ':rules:' in k for k in vocabulary)
        spell_features = spell_slots(commander_setup, db=self.gamedata if spell_rules_required else None)
        features.update(spell_features)
        features.update({'battle:' + k: v for k, v in battle_context(
            environment, turn=turn, province=battle_province).items()})
        # Historical checkpoint name: value is pre-battle HP, not a source flag.
        features.update(research(unit, turn))
        features['teacher_initial_hp'] = hp
        features['generated_pd'] = int(generated_pd)
        inventory = unit.get('combat_inventory') or {}
        levels = {}
        if inventory.get('known') and inventory.get('turn') == turn:
            levels.update(inventory.get('stored_magic_paths') or {})
        levels.update(unit.get('observed_paths') or {})
        for path in 'FAWESDNGBH':
            value = levels.get(path)
            features['stored_path:' + path] = value if value is not None else 0
            features['stored_path:' + path + ':unknown'] = int(value is None)
        unresolved = [k for k in vocabulary if k not in features
                      and ':value:' not in k and not k.startswith(('equipment:', 'worn_equipment:', 'carried_item:'))]
        if unresolved:
            raise ValueError('unresolved checkpoint features: ' + ', '.join(unresolved))
        # Retain proposed spell intent as evidence, never as an encoded effect.
        # Legacy checkpoints omit the new spell-slot feature vocabulary.
        action_coverage = {}
        if commander_setup is not None and 'specific_spell_slots' in commander_setup:
            action_coverage = {
                'specific_spell_slots': deepcopy(commander_setup['specific_spell_slots']),
                'specific_spell_slots_encoded': set(spell_features) <= set(vocabulary),
                'basis': 'requested slot features only; checkpoint vocabulary determines coverage, not casting success',
            }
        return dict(id=unit['instance_id'], side=side, turn=turn,
                    action_coverage=action_coverage,
                    is_commander=unit.get('is_commander'),
                    mount_of=unit.get('rider_iid') if unit.get('is_mount') is True else None,
                    squad_id=unit.get('squad_id'), leader_id=unit.get('leader_id'),
                    features={k: features.get(k, 0) for k in vocabulary})
