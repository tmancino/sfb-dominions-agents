"""Checkpoint-pinned experimental combat inference over explicit feature graphs.

The caller constructs fog-limited or sampled army hypotheses. This module never
reads teacher state, supplies missing features, or authorizes an attack itself.
"""
import hashlib
from pathlib import Path

import torch
from dominions.arena.combat_gnn import CombatGNN
from dominions.arena.combat_graph import build


class Ensemble:
    def __init__(self, checkpoints):
        self.members = []
        for path, expected_sha256 in checkpoints:
            path = Path(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != expected_sha256:
                raise ValueError('combat checkpoint hash mismatch')
            # Local lab checkpoints contain tensors and built-in configuration.
            saved = torch.load(path, map_location='cpu', weights_only=True)
            model = CombatGNN(**saved['model_config'])
            model.load_state_dict(saved['state_dict'])
            model.eval()
            names = tuple(saved['vocabulary'])
            mean, scale = saved['mean'], saved['scale']
            if (mean.shape != (len(names),) or scale.shape != mean.shape
                    or not torch.isfinite(mean).all() or not torch.isfinite(scale).all()
                    or not (scale > 0).all()):
                raise ValueError('invalid checkpoint feature normalization')
            if self.members and names != self.members[0]['names']:
                raise ValueError('ensemble feature schemas differ')
            self.members.append(dict(model=model, names=names, mean=mean, scale=scale,
                                     sha256=digest))
        if not self.members:
            raise ValueError('at least one pinned checkpoint required')

    @property
    def feature_names(self):
        return self.members[0]['names']

    def predict(self, units, *, turn):
        units = list(units)
        if type(turn) is not int or turn < 0 or any(u.get('turn') != turn for u in units):
            raise ValueError('all graph nodes must belong to the current turn hypothesis')
        graph = build(units, self.feature_names)
        predictions = []
        with torch.inference_mode():
            for member in self.members:
                model = member['model']
                inputs = {**graph, 'features': (graph['features'] - member['mean']) / member['scale']}
                if model.commander_pool:
                    if any(type(u.get('is_commander')) is not bool for u in units):
                        raise ValueError('commander pooling requires explicit observed roles')
                    inputs['commander_mask'] = torch.tensor([u['is_commander'] for u in units])
                predictions.append(torch.sigmoid(model(**inputs)))
        values = torch.stack(predictions)
        names = self.members[0]['model'].output_names
        if not torch.isfinite(values).all():
            raise ValueError('nonfinite combat prediction')
        return dict(turn=turn, estimates=dict(zip(names, values.mean(0).tolist(), strict=True)),
                    member_estimates=[dict(zip(names, p.tolist(), strict=True)) for p in values],
                    winner_probability_range=[values[:, 0].min().item(), values[:, 0].max().item()],
                    checkpoints=[m['sha256'] for m in self.members],
                    basis='experimental GNN ensemble; range is model disagreement, not a confidence interval')
