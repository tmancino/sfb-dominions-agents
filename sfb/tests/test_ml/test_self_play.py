"""TDD for the self-play frozen-opponent pool (D1).

The learning policy plays frozen snapshots of itself. This pins the PURE
pool/sampler/cadence logic (no torch): maintain a bounded pool of checkpoint
paths, sample one per episode (recency-weighted with a uniform floor), and
snapshot on a fixed step cadence.
"""
from __future__ import annotations

import random

from sfb.ml.self_play import SelfPlayPool, should_snapshot


def test_pool_starts_empty_and_add_grows():
    pool = SelfPlayPool(capacity=3)
    assert len(pool) == 0
    pool.add("/ck/iter0.pt", step=1000)
    assert len(pool) == 1


def test_pool_is_bounded_evicts_oldest():
    pool = SelfPlayPool(capacity=2)
    pool.add("/ck/a.pt", step=1)
    pool.add("/ck/b.pt", step=2)
    pool.add("/ck/c.pt", step=3)
    paths = pool.paths()
    assert len(pool) == 2
    assert "/ck/a.pt" not in paths   # oldest evicted
    assert "/ck/c.pt" in paths       # newest kept


def test_sample_returns_none_when_empty():
    assert SelfPlayPool(capacity=3).sample(rng=random.Random(0)) is None


def test_sample_returns_a_member():
    pool = SelfPlayPool(capacity=3)
    for i in range(3):
        pool.add(f"/ck/{i}.pt", step=i)
    got = pool.sample(rng=random.Random(0))
    assert got in pool.paths()


def test_sample_is_deterministic_in_rng():
    pool = SelfPlayPool(capacity=5)
    for i in range(5):
        pool.add(f"/ck/{i}.pt", step=i)
    a = [pool.sample(rng=random.Random(7)) for _ in range(1)]
    b = [pool.sample(rng=random.Random(7)) for _ in range(1)]
    assert a == b


def test_recency_weighting_favors_newer_but_keeps_floor():
    # Over many draws, the newest snapshot should be sampled more than the
    # oldest, but the oldest must still appear (uniform floor prevents collapse
    # to only-latest, which would stop exploiting older brawl-prone selves).
    pool = SelfPlayPool(capacity=4, recency_alpha=0.5, uniform_floor=0.1)
    for i in range(4):
        pool.add(f"/ck/{i}.pt", step=i)
    rng = random.Random(123)
    counts = {p: 0 for p in pool.paths()}
    for _ in range(2000):
        counts[pool.sample(rng=rng)] += 1
    assert counts["/ck/3.pt"] > counts["/ck/0.pt"]   # newer favored
    assert counts["/ck/0.pt"] > 0                     # floor keeps oldest alive


def test_snapshot_cadence():
    # Snapshot every `cadence` steps (and never at step 0).
    assert not should_snapshot(step=0, cadence=20000)
    assert should_snapshot(step=20000, cadence=20000)
    assert not should_snapshot(step=20001, cadence=20000)
    assert should_snapshot(step=40000, cadence=20000)


# ── OpponentPool / make_opponent_fn — the train.py self-play contract ──
import numpy as np


def test_opponent_pool_add_and_len(tmp_path):
    from sfb.ml.self_play import OpponentPool
    pool = OpponentPool(str(tmp_path / "pool"), max_size=3, sample_mode="uniform")
    assert len(pool) == 0
    pool.add_checkpoint({"w": np.zeros(2)}, step=0)
    pool.add_checkpoint({"w": np.ones(2)}, step=100, win_rate=0.4)
    assert len(pool) == 2


def test_opponent_pool_bounded(tmp_path):
    from sfb.ml.self_play import OpponentPool
    pool = OpponentPool(str(tmp_path / "p"), max_size=2, sample_mode="uniform")
    for i in range(4):
        pool.add_checkpoint({"w": np.full(2, i)}, step=i * 10)
    assert len(pool) == 2  # bounded


def test_opponent_pool_sample_returns_a_state_dict(tmp_path):
    from sfb.ml.self_play import OpponentPool
    pool = OpponentPool(str(tmp_path / "p"), max_size=4, sample_mode="uniform")
    assert pool.sample_opponent_state_dict() is None  # empty
    pool.add_checkpoint({"w": np.arange(3)}, step=0)
    sd = pool.sample_opponent_state_dict()
    assert sd is not None and "w" in sd


def test_make_opponent_fn_returns_callable_picking_legal_action():
    from sfb.ml.self_play import make_opponent_fn

    class _Net:
        def eval(self): return self
        def forward(self, obs_t, mask_t):
            import torch
            n = mask_t.shape[-1]
            # prefer action 2 if legal
            logits = torch.full((1, n), -1.0)
            logits[0, 2] = 5.0
            return logits, None

    fn = make_opponent_fn(_Net(), "cpu")
    mask = np.zeros(6, dtype=bool)
    mask[2] = True
    mask[4] = True
    a = fn({"observation": np.zeros(8, np.float32), "action_mask": mask}, "opp")
    assert a == 2  # picks the masked-greedy legal action
