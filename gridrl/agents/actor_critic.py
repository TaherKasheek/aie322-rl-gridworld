"""
Policy Gradient: one-step Actor-Critic (Sutton & Barto, 2018, Section 13.5).

Actor:  tabular softmax policy  pi(a | s) = softmax(theta[s, .])
Critic: tabular state values    w[s]  ~  V^pi(s)

Unlike REINFORCE, which waits for the end of the episode and uses the full
Monte Carlo return G_t, the actor-critic updates after EVERY step using the
critic's one-step TD error as the advantage estimate:

    delta = r + gamma * (1 - terminated) * w[s'] - w[s]       (TD error)
    w[s]       += alpha_w * delta                              (critic)
    theta[s,.] += alpha_theta * ( I * delta * grad log pi(a | s)
                                  + beta * grad H(pi(. | s)) ) (actor)
    I          *= gamma

The TD error has much lower variance than G_t - b(s) (it depends on one
reward and one random transition instead of a whole episode), at the cost of
some bias from the critic. As in td.py, a time-limit truncation is not
treated as terminal, so the critic still bootstraps from s'.
"""

from __future__ import annotations

import time

import numpy as np

from ..evaluation import greedy_matrix, start_value
from .reinforce import softmax_rows


class ActorCriticAgent:
    def __init__(self, n_obs: int, n_actions: int, alpha_theta: float = 0.1,
                 alpha_w: float = 0.1, entropy_beta: float = 0.0, gamma: float = 0.99,
                 seed: int = 0):
        self.theta = np.zeros((n_obs, n_actions))   # actor parameters
        self.w = np.zeros(n_obs)                    # critic V(s)
        self.alpha_theta, self.alpha_w, self.gamma = alpha_theta, alpha_w, gamma
        self.entropy_beta = entropy_beta
        self.rng = np.random.default_rng(seed)

    def probs(self, obs: int) -> np.ndarray:
        return softmax_rows(self.theta[obs])

    def act(self, obs: int) -> int:
        return int(self.rng.choice(self.theta.shape[1], p=self.probs(obs)))

    def stochastic_policy(self) -> np.ndarray:
        return softmax_rows(self.theta)

    def greedy_policy(self) -> np.ndarray:
        return greedy_matrix(self.theta)

    def update(self, s, a, r, s2, terminated: bool, I: float) -> None:
        """One actor-critic step from transition (s, a, r, s2)."""
        target = r if terminated else r + self.gamma * self.w[s2]
        delta = target - self.w[s]                           # TD error = advantage estimate
        self.w[s] += self.alpha_w * delta                    # critic update
        pi = self.probs(s)
        grad_log_pi = -pi
        grad_log_pi[a] += 1.0                                # onehot(a) - pi(.|s)
        step = I * delta * grad_log_pi
        if self.entropy_beta:
            log_pi = np.log(pi + 1e-12)
            entropy = -(pi * log_pi).sum()
            step += self.entropy_beta * (-pi * (log_pi + entropy))
        self.theta[s] += self.alpha_theta * step             # actor update


def train_actor_critic(env, n_episodes: int, seed: int, curve_every: int = 50,
                       snapshot_episodes=(), **hp) -> dict:
    """Train a one-step actor-critic; same logging format as train_reinforce."""
    agent = ActorCriticAgent(env.n_obs, env.n_actions, seed=seed, **hp)
    returns, lengths, successes = [], [], []
    curve_x, curve_y, curve_y_stoch, snapshots = [], [], [], {}
    snapshot_episodes = set(snapshot_episodes)
    elapsed, env_steps = 0.0, 0

    def log_progress(ep):
        if curve_every and ep % curve_every == 0:
            curve_x.append(ep)
            curve_y.append(start_value(env, agent.greedy_policy(), agent.gamma))
            curve_y_stoch.append(start_value(env, agent.stochastic_policy(), agent.gamma))
        if ep in snapshot_episodes:
            snapshots[ep] = agent.stochastic_policy()

    log_progress(0)
    for ep in range(1, n_episodes + 1):
        t0 = time.perf_counter()
        obs = env.reset(seed=seed * 1_000 + ep)
        total, steps, I = 0.0, 0, 1.0
        while True:
            a = agent.act(obs)
            obs2, r, term, trunc, info = env.step(a)
            agent.update(obs, a, r, obs2, term, I)           # learn online, every step
            I *= agent.gamma
            total += r
            steps += 1
            obs = obs2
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
        "policy_stochastic": agent.stochastic_policy(),
        "returns": np.array(returns),
        "lengths": np.array(lengths),
        "successes": np.array(successes),
        "curve_x": np.array(curve_x),
        "curve": np.array(curve_y),
        "curve_stochastic": np.array(curve_y_stoch),
        "snapshots": snapshots,
        "train_time": elapsed,
        "env_steps": env_steps,
    }
