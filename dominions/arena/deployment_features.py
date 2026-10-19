"""Sparse initial commander/squad setup descriptors for offline combat graphs."""
import math


def encode(*, commander=None, squad=None):
    """Keep commander and squad coordinates separate; IDs are never features.

    Caller must establish the unit-to-commander/squad join and visibility. None
    means unavailable, whereas the literal native order 'none' is known. These
    descriptors do not reconstruct spell scripts or effective battle behavior.
    """
    result = {}
    for scope, setup, categories in (
        ('commander', commander, ('order', 'target')),
        ('squad', squad, ('order', 'target', 'formation')),
    ):
        result[scope + ':unknown'] = int(setup is None)
        for axis in ('x', 'y'):
            value = None if setup is None else setup.get(axis)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError('finite setup coordinate required')
            result[f'{scope}:{axis}'] = 0 if value is None else value
            result[f'{scope}:{axis}:unknown'] = int(value is None)
        for key in categories:
            value = None if setup is None else setup.get(key)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError('nonempty categorical setup label required')
            result[f'{scope}:{key}:unknown'] = int(value is None)
            if value is not None:
                result[f'{scope}:{key}:value:{value}'] = 1
    return result
