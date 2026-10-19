"""Experimental attribute transfer into an existing combat estimator.

Unseen types map to the closest supported public-stat profile. This is approximate
feature transfer, not evidence that the legacy estimator is calibrated on them.
The original observed composition and each substitution remain in the assessment.
"""
import math

from dominions.arena.public_combat_features import FIELDS, load

# Natural scales prevent HP or movement dominating skill/protection distances.
SCALES = dict(zip(FIELDS, (2, 15, 8, 5, 5, 8, 5, 5, 5, 5, 10), strict=True))


class AttributeTransfer:
    def __init__(self, database, names):
        self.rules = load(database)
        self.names = names
        self.by_name = {}
        for tid, name in sorted(names.items()):
            self.by_name.setdefault(name, []).append(tid)

    def nearest(self, tid, candidates):
        source = self.rules.get(tid, {})
        scored = []
        for other in sorted(candidates):
            target = self.rules.get(other, {})
            common = [k for k in FIELDS if k in source and k in target]
            if len(common) < 6:
                continue
            distance = sum(((source[k] - target[k]) / SCALES[k]) ** 2 for k in common) / len(common)
            scored.append((distance, other, len(common)))
        return min(scored) if scored else None

    def project(self, row, vectorizer):
        vocabulary = getattr(vectorizer, 'vocabulary_', None)
        if vocabulary is None:
            return None
        supported = {int(k[1:]) for k in vocabulary if k.startswith('a') and k[1:].isdigit()}
        defenders = {tid for name, ids in self.by_name.items() if 'd_' + name in vocabulary for tid in ids}
        projected = dict(row)
        transfers = []
        for key, count in row.items():
            if count <= 0 or key in vocabulary:
                continue
            if key.startswith('a') and key[1:].isdigit():
                source = [int(key[1:])]
                candidates = supported
                attacker = True
            elif key.startswith('d_') and key not in {'d_vis_n', 'd_est_total'}:
                source = self.by_name.get(key[2:], [])
                candidates = defenders
                attacker = False
            else:
                continue
            choices = [(match, tid) for tid in source if (match := self.nearest(tid, candidates))]
            if not choices:
                return None
            (distance, target, known), original = min(choices)
            replacement = 'a' + str(target) if attacker else 'd_' + self.names[target]
            projected.pop(key)
            projected[replacement] = projected.get(replacement, 0) + count
            transfers.append(dict(observed_feature=key, substituted_feature=replacement,
                                  observed_type=original, count=count, distance=distance,
                                  shared_attributes=known))
        if not all(math.isfinite(float(v)) for v in projected.values()):
            return None
        return dict(features=projected, substitutions=transfers,
                    basis='experimental public-attribute transfer; calibration unverified',
                    omitted='effective armor/weapons, magic, equipment, bless and formation')
