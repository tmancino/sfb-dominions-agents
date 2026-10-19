"""Experimental attribute-based battle GNN; no trained live policy.

Callers supply pre-battle numeric attributes and directed typed relationships.
Unit IDs are not embeddings. Graph construction, visibility, normalization and
held-out calibration remain the caller's responsibility.
"""
import math

import torch
from torch import nn


class CombatGNN(nn.Module):
    """Typed message passing with separate army pooling and outcome heads.

    Optional mean aggregation normalizes incoming messages per relation and
    army pooling; explicit army counts remain inputs. Sum is the legacy default.
    Edge types may represent squad membership, leadership and opponent contact.
    Default outputs are an attacker-win logit and two casualty-fraction logits.
    commander_losses adds separate attacker/defender commander-fraction heads. They
    are not calibrated probabilities until evaluated on held-out native games.
    commander_pool optionally adds separate commander means/counts per side;
    it requires an explicit observed role mask and changes checkpoint shape.
    winner_mode="strength" replaces the unconstrained winner head with a shared
    log-sum-exp unit-strength comparison. This assumes exchangeable side roles;
    explicit asymmetric battle conditions are not modeled. Legacy remains for
    loading old checkpoints; new strength checkpoints require their mode config.
    bounded_strength adds a shared pre-message base strength plus a bounded
    contextual log-strength adjustment. For identical input features, context
    alone changes the pairwise strength ratio by at most exp(2*context_limit).
    support_strength additionally learns a bounded shared army-support term
    from commander and army pools; it requires explicit commander roles.
    This is an experimental inductive bias, not a verified game rule.
    """

    def __init__(self, feature_dim, *, hidden=32, relations=3, steps=2, aggregation="sum", commander_losses=False, commander_pool=False, winner_mode="legacy", context_limit=1.0, support_pair_context=False):
        super().__init__()
        if min(feature_dim, hidden, relations, steps) <= 0:
            raise ValueError('positive model dimensions required')
        if aggregation not in ('sum', 'mean'):
            raise ValueError('aggregation must be sum or mean')
        if winner_mode not in ("legacy", "strength", "bounded_strength", "support_strength"):
            raise ValueError("unknown winner mode")
        if (type(context_limit) not in (int, float)
                or not math.isfinite(context_limit) or context_limit < 0):
            raise ValueError("finite nonnegative context limit required")
        if winner_mode == "support_strength" and not commander_pool:
            raise ValueError("support strength requires commander pooling")
        if support_pair_context and winner_mode != "support_strength":
            raise ValueError("pair context requires support strength")
        self.support_pair_context = support_pair_context
        self.context_limit = context_limit
        self.winner_mode = winner_mode
        self.aggregation = aggregation
        self.commander_pool = commander_pool
        self.encoder = nn.Linear(feature_dim, hidden)
        self.messages = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(relations))
        self.update = nn.GRUCell(hidden, hidden)
        self.output_names = ("attacker_win", "attacker_soldier_losses", "defender_soldier_losses")
        if commander_losses:
            self.output_names += ("attacker_commander_losses", "defender_commander_losses")
        readout_dim = (4 * hidden + 4) if commander_pool else (2 * hidden + 2)
        self.head = nn.Sequential(nn.Linear(readout_dim, hidden), nn.ReLU(), nn.Linear(hidden, len(self.output_names)))
        if winner_mode in ("strength", "bounded_strength", "support_strength"):
            self.unit_strength = nn.Linear(hidden, 1)
        if winner_mode in ("bounded_strength", "support_strength"):
            self.base_strength = nn.Linear(hidden, 1)
        if winner_mode == "support_strength":
            self.army_support = nn.Sequential(
                nn.Linear(4 * hidden + 4 if support_pair_context else 2 * hidden + 1, hidden),
                nn.Tanh(), nn.Linear(hidden, 1))
        self.steps = steps

    def forward(self, features, sides, edge_index, edge_types, *, commander_mask=None):
        n = features.shape[0]
        if features.ndim != 2 or sides.shape != (n,) or not torch.isfinite(features).all():
            raise ValueError('finite node features and one side per node required')
        if not ((sides == 0) | (sides == 1)).all() or not (sides == 0).any() or not (sides == 1).any():
            raise ValueError('both army sides required')
        if edge_index.ndim != 2 or edge_index.shape[0] != 2 or edge_types.shape != (edge_index.shape[1],):
            raise ValueError('directed edge indices and types required')
        if edge_index.dtype != torch.long or edge_types.dtype != torch.long:
            raise ValueError('integer edge indices and types required')
        if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= n):
            raise ValueError('edge outside graph')
        if edge_types.numel() and (edge_types.min() < 0 or edge_types.max() >= len(self.messages)):
            raise ValueError('unknown relationship type')
        if self.commander_pool and (commander_mask is None
                or commander_mask.shape != (n,) or commander_mask.dtype != torch.bool
                or commander_mask.device != features.device):
            raise ValueError('explicit boolean commander mask on feature device required')
        h = torch.relu(self.encoder(features))
        initial = h
        for _ in range(self.steps):
            message = torch.zeros_like(h)
            for relation, layer in enumerate(self.messages):
                selected = edge_types == relation
                source, target = edge_index[:, selected]
                contribution = torch.zeros_like(h)
                contribution.index_add_(0, target, layer(h[source]))
                if self.aggregation == 'mean':
                    degree = torch.bincount(target, minlength=n).to(h).clamp_min(1)
                    contribution = contribution / degree[:, None]
                message = message + contribution
            h = self.update(message, h)
        pooled = [(h[sides == side].mean(0) if self.aggregation == 'mean'
                   else h[sides == side].sum(0)) for side in (0, 1)]
        counts = torch.stack([(sides == side).sum() for side in (0, 1)]).to(h)
        readout = [*pooled, torch.log1p(counts)]
        if self.commander_pool:
            masks = [(sides == side) & commander_mask for side in (0, 1)]
            # Count zero explicitly distinguishes an absent commander group.
            commander_counts = torch.stack([mask.sum() for mask in masks]).to(h)
            commanders = [h[mask].sum(0) / mask.sum().clamp_min(1).to(h)
                          for mask in masks]
            readout.extend([*commanders, torch.log1p(commander_counts)])
        output = self.head(torch.cat(readout))
        if self.winner_mode in ("strength", "bounded_strength", "support_strength"):
            # Shared positive unit strengths: count is retained by summation.
            # Swapping sides negates this logit; no hidden side-specific bias.
            score = self.unit_strength(h).squeeze(-1)
            if self.winner_mode in ("bounded_strength", "support_strength"):
                score = (self.base_strength(initial).squeeze(-1)
                         + self.context_limit * torch.tanh(score))
            log_strength = [torch.logsumexp(score[sides == side], dim=0)
                            for side in (0, 1)]
            if self.winner_mode == "support_strength":
                # Shared army context allows commanders to affect troop value.
                # Mask absent commanders; the same function serves both sides.
                for side in (0, 1):
                    context = torch.cat((pooled[side], commanders[side],
                                         torch.log1p(commander_counts[side]).reshape(1)))
                    if self.support_pair_context:
                        other = 1 - side
                        context = torch.cat((pooled[side], commanders[side],
                                             pooled[other], commanders[other],
                                             torch.log1p(torch.stack((counts[side], counts[other],
                                                                      commander_counts[side], commander_counts[other])))))
                    support = self.context_limit * torch.tanh(self.army_support(context).squeeze())
                    log_strength[side] = log_strength[side] + support * (commander_counts[side] > 0)
            output = torch.cat(((log_strength[0]-log_strength[1]).reshape(1), output[1:]))
        return output
