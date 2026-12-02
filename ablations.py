"""
Ablation study: how design choices affect performance.

A. State representation  -- full state (position + coin mask) vs position only
                            (Q-learning, REINFORCE, Actor-Critic).
B. Reward design         -- remove the step cost, remove the coin reward,
                            or make traps cheap. Policies are trained with the
                            modified reward but evaluated with the ORIGINAL
                            reward, so returns stay comparable.
C. Environment stochasticity -- slip probability 0.0 / 0.1 / 0.2 / 0.3.
D. Training budget       -- REINFORCE with 3000 vs 10000 episodes.

All settings use TRAIN_SEEDS and the same 200 evaluation episodes as the
main experiment. Output: results/ablations.csv
Usage:  python ablations.py
"""

import csv
import os

import numpy as np

from gridrl import config as C
from gridrl.agents.actor_critic import train_actor_critic
from gridrl.agents.reinforce import train_reinforce
from gridrl.agents.td import train_td
from gridrl.agents.value_iteration import value_iteration
from gridrl.env import GridWorld
from gridrl.evaluation import evaluate, start_value


def train(method, env, seed, episodes=C.TRAIN_EPISODES):
    if method == "vi":
        return value_iteration(env, C.GAMMA, track_policy_value=False, **C.VALUE_ITERATION)["policy"]
    if method == "reinforce":
        return train_reinforce(env, episodes, seed, curve_every=0, **C.REINFORCE)["policy"]
    if method == "actor_critic":
        return train_actor_critic(env, episodes, seed, curve_every=0, **C.ACTOR_CRITIC)["policy"]
    hp = C.QLEARNING if method == "qlearning" else C.SARSA
    return train_td(env, episodes, seed, method=method, curve_every=0, **hp)["policy"]


def run_setting(study, setting, method, train_env, eval_env, episodes=C.TRAIN_EPISODES):
    seeds = [0] if method == "vi" else C.TRAIN_SEEDS       # VI is deterministic
    per_run = []
    for seed in seeds:
        policy = train(method, train_env, seed, episodes)
        ev = evaluate(eval_env, policy, C.EVAL_EPISODES, C.EVAL_SEED_OFFSET)
        ev["v0_exact"] = start_value(eval_env, policy, C.GAMMA)
        per_run.append(ev)
    row = {"study": study, "setting": setting, "method": method, "runs": len(seeds)}
    for k in ("mean_return", "mean_success", "mean_trap", "mean_truncated",
              "mean_coins", "mean_length", "v0_exact"):
        vals = np.array([r[k] for r in per_run])
        row[k] = float(vals.mean())
        row[k + "_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    print(f"{study:9s} {setting:22s} {method:10s} return {row['mean_return']:6.2f} "
          f"success {row['mean_success']:.2f} trap {row['mean_trap']:.2f} coins {row['mean_coins']:.2f}")
    return row


def main():
    rows = []
    base = GridWorld()

    # A. state representation
    for method in ("qlearning", "reinforce", "actor_critic"):
        rows.append(run_setting("state", "full (pos + coins)", method, base, base))
        pos_env = GridWorld(obs_mode="position")
        rows.append(run_setting("state", "position only", method, pos_env, pos_env))

    # B. reward design (train with modified reward, evaluate with the original one)
    variants = {
        "baseline": {},
        "no step cost": {"step": 0.0},
        "no coin reward": {"coin": 0.0},
        "cheap traps (-2)": {"trap": -2.0},
    }
    for name, change in variants.items():
        train_env = GridWorld(rewards=dict(C.REWARDS, **change))
        for method in ("vi", "qlearning"):
            rows.append(run_setting("reward", name, method, train_env, base))

    # C. slip probability
    for p in (0.0, 0.1, 0.2, 0.3):
        env = GridWorld(slip_prob=p)
        for method in ("vi", "qlearning", "sarsa", "actor_critic"):
            rows.append(run_setting("slip", f"slip = {p}", method, env, env))

    # D. training budget for REINFORCE
    for episodes in (3000, 10000):
        rows.append(run_setting("budget", f"{episodes} episodes", "reinforce", base, base, episodes))

    with open(os.path.join("results", "ablations.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
