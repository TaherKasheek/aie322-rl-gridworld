"""Sanity checks for the environment. Run with:  python -m pytest -q  (or python tests/test_env.py)"""

import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gridrl.env import GridWorld  # noqa: E402


def test_model_probabilities_sum_to_one():
    env = GridWorld()
    assert np.allclose(env.prob.sum(axis=2), 1.0)


def test_goal_and_coins_reachable():
    env = GridWorld()
    seen, queue = {env.start}, deque([env.start])
    while queue:
        r, c = queue.popleft()
        if (r, c) in env.traps or (r, c) == env.goal:
            continue
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < env.height and 0 <= n[1] < env.width and n not in env.walls and n not in seen:
                seen.add(n)
                queue.append(n)
    assert env.goal in seen
    assert all(coin in seen for coin in env.coins)


def test_step_matches_model():
    """Empirical transition frequencies must match the tabulated model."""
    env = GridWorld(seed=0)
    s = env.encode(4, 4, 0)
    a = 0
    counts = {}
    for _ in range(20000):
        env.reset()
        env.state = s
        _, _, _, _, info = env.step(a)
        counts[info["state"]] = counts.get(info["state"], 0) + 1
    for k in range(3):
        s2, p = env.next_state[s, a, k], env.prob[s, a, k]
        assert abs(counts.get(s2, 0) / 20000 - p) < 0.01


def test_coin_collected_once_and_wall_bump():
    env = GridWorld(slip_prob=0.0)
    env.reset()
    env.state = env.encode(3, 0, 0)          # left of coin at (3,1)
    _, r, _, _, info = env.step(1)          # move Right onto the coin
    assert info["event"] == "coin" and np.isclose(r, env.rewards["step"] + env.rewards["coin"])
    env.step(3)                              # back Left
    _, r, _, _, _ = env.step(1)             # Right again: coin is gone
    assert np.isclose(r, env.rewards["step"])
    env.state = env.encode(0, 0, 0)
    _, r, _, _, info = env.step(0)          # Up into the border
    assert info["event"] == "bump" and np.isclose(r, env.rewards["step"] + env.rewards["bump"])


def test_truncation():
    env = GridWorld(slip_prob=0.0, max_steps=5)
    env.reset()
    for i in range(5):
        _, _, term, trunc, _ = env.step(0)   # keep bumping into the top border
    assert not term and trunc


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
