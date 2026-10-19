"""Compose static and observed unit descriptors without inspecting outcome labels."""
import math

from dominions.arena.carried_item_features import encode as carried_items
from dominions.arena.equipment_features import encode as equipment
from dominions.arena.instance_features import encode as instance
from dominions.arena.unit_attribute_features import attributes

STATIC_CAPABILITIES = tuple((
    'F A W E S D N G B H holy leader magicleader undeadleader ap mounted '
    'reinvigoration inanimate undead demon magicbeing animal coldblood flying '
    'undisciplined formationfighter standard inspirational slashres bluntres '
    'pierceres shockres fireres coldres poisonres acidres darkvision blind '
    'awe fear berserk regeneration ethereal trample shrinkhp cold heat coldpower firepower'
).split())


def encode(unit, *, db, equipment_profile, observation_turn, item_reference_db=None,
           base_attribute_cache=None):
    """Caller provides a pre-battle observation and matching pinned rules profile.

    Turn validation prevents mixing snapshots; it cannot prove that a caller's
    snapshot was captured before combat. Training manifests must establish that
    provenance independently. Unobserved instance values retain unknown masks.
    Static equipment is innate equipment, not a substitute for carried items.
    Output is sparse: fit any vocabulary on training data only.
    """
    if type(observation_turn) is not int or unit.get('turn') != observation_turn:
        raise ValueError('unit is not from the requested observation turn')
    unit = with_current_inventory(unit, observation_turn)
    if equipment_profile.get('type_id') != unit.get('type_id'):
        raise ValueError('equipment profile does not match unit type')
    base = attributes([(unit['type_id'], 1)], db, cache=base_attribute_cache)
    result = {'base:' + k: v for k, v in base.items()
              if k.endswith(':mean') or k.endswith(':unknown')}
    static = equipment_profile.get('base') or {}
    for key in STATIC_CAPABILITIES:
        raw = static.get(key)
        missing = raw in (None, '')
        value = 0.0 if missing else float(raw)
        if not math.isfinite(value):
            raise ValueError('nonfinite static capability: ' + key)
        result['static:' + key] = value
        result['static:' + key + ':unlisted'] = int(missing)
    result.update({'equipment:' + k: v for k, v in equipment(equipment_profile).items()})
    result.update({'instance:' + k: v for k, v in instance(unit).items()})
    result.update({'carried_item:' + k: v
                   for k, v in carried_items(unit.get('equipped_items'), db).items()})
    if item_reference_db is not None:
        from dominions.arena.carried_equipment import features as worn_equipment

        result.update({'worn_equipment:' + k: v for k, v in worn_equipment(
            unit.get('equipped_items'), item_reference_db).items()})
    return result


def with_current_inventory(unit, observation_turn):
    """Normalize live perception inventory to the training observation contract.

    Never replace explicit flat observations silently or reuse a stale inventory.
    This transports observations only; it does not establish model coverage.
    """
    inventory = unit.get('combat_inventory')
    if inventory is None:
        return unit
    result = dict(unit)
    current = (inventory.get('known') is True and inventory.get('turn') == observation_turn)
    for flat, nested in [('equipped_items', 'items_by_slot'),
                         ('carried_resources', 'carried_resources')]:
        value = inventory.get(nested) if current else None
        if flat in unit and unit[flat] != value:
            raise ValueError('conflicting live and flat inventory: ' + flat)
        # Native signed slots are preserved by perception, but negative IDs
        # have no decoded equipment semantics. Keep the raw observation intact
        # and mark equipment unknown instead of inventing an absolute item ID.
        # Independently decoded carried gems remain usable.
        if (flat == 'equipped_items' and isinstance(value, dict)
                and any(type(item) is int and item < 0 for item in value.values())):
            value = None
        result[flat] = value
    return result
