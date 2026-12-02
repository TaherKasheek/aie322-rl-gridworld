"""
Hyper-parameter selection (run BEFORE run_experiments.py).

Small grid search for each sample-based method. Every configuration is
trained on the TUNING_SEEDS only, and scored by the exact expected
discounted return V^pi(s0) of the final greedy policy (computed from the
model, so there is no sampling noise and no evaluation episodes are used).
The final experiments use different training seeds and separate evaluation
episodes, so the reported results were never used to pick hyper-parameters.

Output: results/tuning.csv  (also used for the sensitivity figure)
Usage:  python tune.py
"""

import csv
import itertools
import os

import numpy as np

from gridrl import config as C
from gridrl.agents.actor_critic import train_actor_critic
from gridrl.agents.reinforce import train_reinforce
from gridrl.agents.td import train_td
from gridrl.env import GridWorld

OUT = os.path.join("results", "tuning.csv")

GRIDS = {
    "qlearning": {"alpha": [0.05, 0.1, 0.2, 0.5]},
    "sarsa": {"alpha": [0.05, 0.1, 0.2, 0.5]},
    "reinforce": {"alpha_theta": [0.01, 0.05, 0.1], "entropy_beta": [0.0, 0.02, 0.1, 0.3]},
    "actor_critic": {"alpha_theta": [0.03, 0.1, 0.3], "alpha_w": [0.03, 0.1, 0.3]},
}
BASE = {"qlearning": C.QLEARNING, "sarsa": C.SARSA, "reinforce": C.REINFORCE,
        "actor_critic": C.ACTOR_CRITIC}


def main():
    os.makedirs("results", exist_ok=True)
    env = GridWorld()
    rows = []
    for method, grid in GRIDS.items():
        keys = list(grid)
        for values in itertools.product(*grid.values()):
            hp = dict(BASE[method], **dict(zip(keys, values)))
            scores = []
            for seed in C.TUNING_SEEDS:
                if method == "reinforce":
                    out = train_reinforce(env, C.TRAIN_EPISODES, seed, curve_every=C.TRAIN_EPISODES, **hp)
                elif method == "actor_critic":
                    out = train_actor_critic(env, C.TRAIN_EPISODES, seed, curve_every=C.TRAIN_EPISODES, **hp)
                else:
                    out = train_td(env, C.TRAIN_EPISODES, seed, method=method,
                                   curve_every=C.TRAIN_EPISODES, **hp)
                scores.append(out["curve"][-1])     # exact V^pi(s0) after training
            row = {"method": method, **{k: hp[k] for k in keys},
                   "mean_v0": float(np.mean(scores)), "std_v0": float(np.std(scores))}
            rows.append(row)
            print(row)

    fields = ["method", "alpha", "alpha_theta", "alpha_w", "entropy_beta", "mean_v0", "std_v0"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print("\nBest configuration per method (copy into gridrl/config.py):")
    for method in GRIDS:
        best = max((r for r in rows if r["method"] == method), key=lambda r: r["mean_v0"])
        print(f"  {method:10s} {best}")


if __name__ == "__main__":
    main()
