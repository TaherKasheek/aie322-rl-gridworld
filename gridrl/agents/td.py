"""
Temporal-Difference control: Q-learning and SARSA (Sutton & Barto, 2018, Ch. 6).

Both learn a table Q(s, a) from experience, without a model, and act
epsilon-greedily. They differ only in the bootstrap target:

    Q-learning (off-policy):  target = r + gamma * max_a' Q(s', a')
    SARSA      (on-policy):   target = r + gamma * Q(s', a'),  a' ~ eps-greedy(s')

    Q(s, a) <- Q(s, a) + alpha * (target - Q(s, a))

If the episode *terminated* (goal or trap) the target is just r. If it was
only *truncated* by the time limit we still bootstrap, because the state
itself is not terminal (Pardo et al., 2018).

Exploration: epsilon decays linearly from eps_start to eps_end over the first
``eps_decay_frac`` of the episodes and then stays at eps_end.
"""

from __future__ import annotations

import time

import numpy as np

from ..evaluation import greedy_matrix, start_value


class TDAgent:
    def __init__(self, n_obs: int, n_actions: int, method: str = "qlearning",
                 alpha: float = 0.2, gamma: float = 0.99, eps_start: float = 1.0,
                 eps_end: float = 0.05, eps_decay_frac: float = 0.6, seed: int = 0):
        assert method in ("qlearning", "sarsa")
        self.method = method
        self.Q = np.zeros((n_obs, n_actions))
        self.alpha, self.gamma = alpha, gamma
        self.eps_start, self.eps_end, self.eps_decay_frac = eps_start, eps_end, eps_decay_frac
        self.epsilon = eps_start
        self.rng = np.random.default_rng(seed)

    # ---- behaviour policy ---------------------------------------------
    def act(self, obs: int) -> int:
        """Epsilon-greedy action; ties between equal Q-values broken at random."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.Q.shape[1]))
        q = self.Q[obs]
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def set_epsilon(self, episode: int, n_episodes: int) -> None:
        frac = min(1.0, episode / max(1, self.eps_decay_frac * n_episodes))
        self.epsilon = self.eps_start + frac * (self.eps_end - self.eps_start)

    def greedy_policy(self) -> np.ndarray:
        return greedy_matrix(self.Q)

    # ---- one TD update ------------------------------------------------
    def update(self, obs, a, r, obs2, a2, terminated: bool) -> None:
        if terminated:
            target = r
        elif self.method == "qlearning":
            target = r + self.gamma * self.Q[obs2].max()
        else:  # SARSA uses the action actually chosen next
            target = r + self.gamma * self.Q[obs2, a2]
        self.Q[obs, a] += self.alpha * (target - self.Q[obs, a])


def train_td(env, n_episodes: int, seed: int, method: str = "qlearning",
             curve_every: int = 50, snapshot_episodes=(), **hp) -> dict:
    """Train a Q-learning or SARSA agent and log everything we need later.

    Episode i uses environment seed  seed * 1_000 + i  (never overlaps with
    the evaluation seeds, which start at config.EVAL_SEED_OFFSET).
    """
    agent = TDAgent(env.n_obs, env.n_actions, method=method, gamma=hp.pop("gamma", 0.99),
                    seed=seed, **hp)
    returns, lengths, successes = [], [], []
    curve_x, curve_y, snapshots = [], [], {}
    snapshot_episodes = set(snapshot_episodes)
    elapsed, env_steps = 0.0, 0

    def log_progress(ep):
        if curve_every and ep % curve_every == 0:
            curve_x.append(ep)
            curve_y.append(start_value(env, agent.greedy_policy(), agent.gamma))
        if ep in snapshot_episodes:
            snapshots[ep] = agent.greedy_policy().argmax(axis=1)

    log_progress(0)
    for ep in range(1, n_episodes + 1):
        t0 = time.perf_counter()
        agent.set_epsilon(ep - 1, n_episodes)
        obs = env.reset(seed=seed * 1_000 + ep)
        a = agent.act(obs)
        total, steps = 0.0, 0
        while True:
            obs2, r, term, trunc, info = env.step(a)
            a2 = agent.act(obs2)            # next action (needed by SARSA; also used to act)
            agent.update(obs, a, r, obs2, a2, term)
            total += r
            steps += 1
            obs, a = obs2, a2
            if term or trunc:
                break
        elapsed += time.perf_counter() - t0
        env_steps += steps
        returns.append(total)
        lengths.append(steps)
        successes.append(info["event"] == "goal")
        log_progress(ep)

    return {
        "agent": agent,
        "policy": agent.greedy_policy(),
        "returns": np.array(returns),
        "lengths": np.array(lengths),
        "successes": np.array(successes),
        "curve_x": np.array(curve_x),
        "curve": np.array(curve_y),
        "snapshots": snapshots,
        "train_time": elapsed,
        "env_steps": env_steps,
    }
