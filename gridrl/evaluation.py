"""
Evaluation utilities shared by all methods.

Two complementary ways to measure a policy:

1. ``evaluate`` -- run N fresh episodes (Monte Carlo) in the real environment
   and record return, success, traps, coins and length. This is the main
   evaluation protocol in the report.
2. ``exact_policy_value`` -- solve the Bellman expectation equation
   V = r_pi + gamma * P_pi V with the known model. This gives the exact
   expected discounted return from the start state without sampling noise.
   It is used to draw clean convergence curves during training.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Policies are given as matrices pi[obs, a] of action probabilities.
# A deterministic policy is a one-hot matrix.
# --------------------------------------------------------------------------
def greedy_matrix(values: np.ndarray) -> np.ndarray:
    """One-hot policy that picks argmax over the last axis (ties -> first)."""
    pi = np.zeros_like(values, dtype=float)
    pi[np.arange(values.shape[0]), values.argmax(axis=1)] = 1.0
    return pi


def exact_policy_value(env, pi_obs: np.ndarray, gamma: float) -> np.ndarray:
    """Exact V^pi for every full state (infinite horizon, discounted).

    Builds the state-to-state matrix P_pi and expected reward r_pi from the
    tabulated model and solves the linear system (I - gamma P_pi) V = r_pi.
    """
    pi = env.policy_over_states(pi_obs)                      # (S, A)
    S = env.n_states
    w = pi[:, :, None] * env.prob                            # (S, A, 3) prob of each branch
    r_pi = (w * env.reward).sum(axis=(1, 2))
    P = np.zeros((S, S))
    cont = w * (~env.done)                                   # no continuation after termination
    rows = np.repeat(np.arange(S), cont.shape[1] * cont.shape[2])
    np.add.at(P, (rows, env.next_state.reshape(-1)), cont.reshape(-1))
    return np.linalg.solve(np.eye(S) - gamma * P, r_pi)


def start_value(env, pi_obs: np.ndarray, gamma: float) -> float:
    return float(exact_policy_value(env, pi_obs, gamma)[env.start_state])


# --------------------------------------------------------------------------
# Monte Carlo evaluation
# --------------------------------------------------------------------------
def run_episode(env, pi_obs: np.ndarray, seed: int, rng: np.random.Generator | None = None,
                record: bool = False):
    """Play one episode with policy pi_obs. Actions are sampled from pi
    (for a one-hot policy this is just the greedy action)."""
    obs = env.reset(seed=seed)
    rng = rng or np.random.default_rng(seed + 7)
    total, coins, steps = 0.0, 0, 0
    trajectory = [env.state] if record else None
    while True:
        p = pi_obs[obs]
        a = int(p.argmax()) if p.max() == 1.0 else int(rng.choice(len(p), p=p))
        obs, r, term, trunc, info = env.step(a)
        total += r
        steps += 1
        coins = info["coins"]
        if record:
            trajectory.append(env.state)
        if term or trunc:
            return {
                "return": total,
                "success": info["event"] == "goal",
                "trap": info["event"] == "trap",
                "truncated": bool(trunc),
                "coins": coins,
                "length": steps,
                "trajectory": trajectory,
            }


def evaluate(env, pi_obs: np.ndarray, n_episodes: int, seed_offset: int) -> dict:
    """Run ``n_episodes`` evaluation episodes with seeds seed_offset + i."""
    eps = [run_episode(env, pi_obs, seed_offset + i) for i in range(n_episodes)]
    out = {k: np.array([e[k] for e in eps], dtype=float)
           for k in ("return", "success", "trap", "truncated", "coins", "length")}
    summary = {f"mean_{k}": float(v.mean()) for k, v in out.items()}
    summary["std_return"] = float(out["return"].std())
    return summary
