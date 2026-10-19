"""Small, label-masked training primitives for the experimental combat GNN.

This module deliberately does not construct examples or fill missing labels.
Callers provide graph batches and the masks emitted by ``graph_targets.encode``.
Every iteration checkpoint is a new immutable file so interrupted experiments
remain resumable and auditable.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import torch
from dominions.arena.graph_targets import HEADS
from torch.nn import functional as F


def masked_multitask_loss(logits, targets, masks, *, casualty_weight=1.0):
    """Compute winner/casualty loss using only explicitly known targets.

    ``logits``, ``targets`` and ``masks`` are ``[batch, len(HEADS)]`` tensors.
    Winner uses binary cross-entropy on its logit; casualty fractions use
    smooth-L1 after sigmoid. A wholly unknown head contributes zero and is
    omitted from its reported denominator.
    """
    if (type(casualty_weight) not in (int, float)
            or not torch.isfinite(torch.tensor(casualty_weight))
            or casualty_weight < 0):
        raise ValueError("casualty_weight must be finite and nonnegative")
    if logits.ndim != 2 or logits.shape[1] != len(HEADS):
        raise ValueError("logits must be [batch, five combat heads]")
    if targets.shape != logits.shape or masks.shape != logits.shape:
        raise ValueError("targets and masks must match logits shape")
    if masks.dtype is not torch.bool:
        raise ValueError("target masks must be boolean")
    if not torch.isfinite(logits).all() or not torch.isfinite(targets).all():
        raise ValueError("finite logits and targets required")
    if ((targets < 0) | (targets > 1)).any():
        raise ValueError("targets must be in [0,1]")
    losses = []
    details = {}
    for index, name in enumerate(HEADS):
        known = masks[:, index]
        if known.any():
            if index == 0:
                value = F.binary_cross_entropy_with_logits(
                    logits[known, index], targets[known, index]
                )
            else:
                value = F.smooth_l1_loss(
                    torch.sigmoid(logits[known, index]), targets[known, index]
                ) * casualty_weight
            losses.append(value)
            details[name] = {"loss": value.detach(), "count": int(known.sum())}
        else:
            details[name] = {"loss": logits.new_zeros(()), "count": 0}
    if not losses:
        raise ValueError("at least one known target is required")
    return torch.stack(losses).sum(), details


def save_iteration_checkpoint(path, *, model, iteration, optimizer=None, payload=None):
    """Save one immutable iteration checkpoint and return its path.

    ``path`` is a filename stem (``epoch.pt`` becomes ``epoch-000003.pt``).
    Existing files are never replaced; callers must choose a new iteration.
    Include ``model_config`` in ``payload`` when the checkpoint must be loaded
    by the inference ensemble; this helper preserves caller metadata verbatim.
    """
    if type(iteration) is not int or iteration < 0:
        raise ValueError("iteration must be a nonnegative integer")
    path = Path(path)
    suffix = path.suffix or ".pt"
    stem = path.with_suffix("") if path.suffix else path
    destination = stem.parent / f"{stem.name}-{iteration:06d}{suffix}"
    if destination.exists():
        raise FileExistsError(destination)
    state = dict(payload or {})
    state.update(iteration=iteration, state_dict=model.state_dict())
    if optimizer is not None:
        state["optimizer_state"] = optimizer.state_dict()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="wb", dir=destination.parent, prefix=f".{destination.name}.",
                suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        # link(2) publishes atomically and refuses to replace an existing file.
        os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination
