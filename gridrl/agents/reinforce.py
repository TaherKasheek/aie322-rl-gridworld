"""
Policy Gradient: REINFORCE with a learned state-value baseline
(Williams, 1992; Sutton & Barto, 2018, Section 13.4).

Policy: tabular softmax over action preferences theta[s, a]

    pi(a | s) = exp(theta[s, a]) / sum_b exp(theta[s, b])

Baseline: a table of state values w[s] (learned by Monte Carlo regression).

After each complete episode, for every step t with return
G_t = sum_{k=t}^{T-1} gamma^(k-t) r_{k+1}:

    delta_t   = G_t - w[s_t]
    w[s_t]   += alpha_w * delta_t
    theta[s_t] += alpha_theta * ( gamma^t * delta_t * grad log pi(a_t | s_t)
                                  + beta * grad H(pi(. | s_t)) )

For a tabular softmax the score function is simply
    grad_{theta[s, .]} log pi(a | s) = onehot(a) - pi(. | s)
and the gradient of the policy entropy H = -sum_b pi_b log pi_b is
    grad_{theta[s, b]} H = -pi_b * (log pi_b + H).

The entropy bonus (weight beta, Williams & Peng, 1991; Mnih et al., 2016)
keeps the policy from becoming deterministic too early. Without it the agent
often locks into a local optimum (deliberately ending the episode in a nearby
trap, which costs less than wandering until the time limit); see the report.

The baseline does not change the expected gradient, it only reduces its
variance, which matters a lot here because returns range from -10 to +19.
"""

from __future__ import annotations

import time

import numpy as np

from ..evaluation import greedy_matrix, start_value


def softmax_rows(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=-1, keepdims=True)     # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class ReinforceAgent:
    def __init__(self, n_obs: int, n_actions: int, alpha_theta: float = 0.2,
                 alpha_w: float = 0.1, entropy_beta: float = 0.0, gamma: float = 0.99,
                 seed: int = 0):
        self.theta = np.zeros((n_obs, n_actions))   # policy parameters
        self.w = np.zeros(n_obs)                    # baseline V(s)
        self.alpha_theta, self.alpha_w, self.gamma = alpha_theta, alpha_w, gamma
        self.entropy_beta = entropy_beta
        self.rng = np.random.default_rng(seed)

    def probs(self, obs: int) -> np.ndarray:
        return softmax_rows(self.theta[obs])

    def act(self, obs: int) -> int:
        """Sample an action from the stochastic policy (this is the exploration)."""
        return int(self.rng.choice(self.theta.shape[1], p=self.probs(obs)))

    def stochastic_policy(self) -> np.ndarray:
        return softmax_rows(self.theta)

    def greedy_policy(self) -> np.ndarray:
        return greedy_matrix(self.theta)

    def update(self, observations, actions, rewards) -> None:
        """Monte Carlo policy-gradient update from one finished episode."""
        G = 0.0
        returns = np.zeros(len(rewards))
        for t in reversed(range(len(rewards))):     # G_t computed backwards
            G = rewards[t] + self.gamma * G
            returns[t] = G
        for t, (s, a) in enumerate(zip(observations, actions)):
            delta = returns[t] - self.w[s]
            self.w[s] += self.alpha_w * delta                       # baseline update
            pi = self.probs(s)
            grad_log_pi = -pi
            grad_log_pi[a] += 1.0                                   # onehot(a) - pi(.|s)
            step = (self.gamma ** t) * delta * grad_log_pi
            if self.entropy_beta:
                log_pi = np.log(pi + 1e-12)
                entropy = -(pi * log_pi).sum()
                step += self.entropy_beta * (-pi * (log_pi + entropy))  # entropy gradient
            self.theta[s] += self.alpha_theta * step


def train_reinforce(env, n_episodes: int, seed: int, curve_every: int = 50,
                    snapshot_episodes=(), **hp) -> dict:
    """Train REINFORCE-with-baseline; same logging as train_td."""
    agent = ReinforceAgent(env.n_obs, env.n_actions, seed=seed, **hp)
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
        observations, actions, rewards = [], [], []
        while True:                                 # 1) generate a full episode with pi
            a = agent.act(obs)
            obs2, r, term, trunc, info = env.step(a)
            observations.append(obs)
            actions.append(a)
            rewards.append(r)
            obs = obs2
            if term or trunc:
                break
        agent.update(observations, actions, rewards)  # 2) Monte Carlo PG update
        elapsed += time.perf_counter() - t0
        env_steps += len(rewards)
        returns.append(sum(rewards))
        lengths.append(len(rewards))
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
