"""
Dynamic Programming: Value Iteration (Sutton & Barto, 2018, Section 4.4).

Value Iteration needs the full model p(s', r | s, a), which the environment
provides as arrays. Each sweep applies the Bellman optimality backup to every
state at once (synchronous / "Jacobi" updates):

    Q_k(s, a)   = sum_{s', r} p(s', r | s, a) * [ r + gamma * (1 - done) * V_k(s') ]
    V_{k+1}(s)  = max_a Q_k(s, a)

and stops when  max_s |V_{k+1}(s) - V_k(s)| < theta.  The greedy policy
pi(s) = argmax_a Q(s, a) is then optimal (up to theta).
"""

from __future__ import annotations

import time

import numpy as np

from ..evaluation import greedy_matrix, start_value


def q_from_v(env, V: np.ndarray, gamma: float) -> np.ndarray:
    """One-step look-ahead: Q(s, a) from V using the exact model."""
    cont = (~env.done).astype(float)
    return (env.prob * (env.reward + gamma * cont * V[env.next_state])).sum(axis=2)


def value_iteration(env, gamma: float, theta: float = 1e-8, max_sweeps: int = 10_000,
                    track_policy_value: bool = True):
    """Run Value Iteration.

    Returns a dict with the optimal values V, the greedy policy, the Bellman
    residual per sweep, the exact start-state value of the greedy policy after
    each sweep (for convergence plots), per-sweep policy snapshots and the
    wall-clock time spent on the sweeps themselves.
    """
    V = np.zeros(env.n_states)
    deltas, curve, snapshots = [], [], []
    elapsed = 0.0
    for sweep in range(1, max_sweeps + 1):
        t0 = time.perf_counter()
        Q = q_from_v(env, V, gamma)           # Bellman optimality backup ...
        V_new = Q.max(axis=1)                 # ... for all states at once
        delta = float(np.abs(V_new - V).max())
        V = V_new
        elapsed += time.perf_counter() - t0   # time only the algorithm, not the logging

        deltas.append(delta)
        greedy = Q.argmax(axis=1)
        snapshots.append(greedy.copy())
        if track_policy_value:
            curve.append(start_value(env, greedy_matrix(Q), gamma))
        if delta < theta:
            break
    Q = q_from_v(env, V, gamma)
    return {
        "V": V,
        "Q": Q,
        "policy": greedy_matrix(Q),
        "deltas": np.array(deltas),
        "curve": np.array(curve),
        "snapshots": np.array(snapshots),
        "sweeps": len(deltas),
        "train_time": elapsed,
    }
