"""
Main experiment: train every method on the same game and evaluate it.

Protocol (identical for all methods)
------------------------------------
* Same environment, reward design, discount factor (gamma = 0.99) and time limit.
* Value Iteration: run to convergence (theta = 1e-8) with the known model.
  It is deterministic, so it is repeated 5 times only to measure run time.
* Q-learning, SARSA, REINFORCE, Actor-Critic: 3000 training episodes each,
  20 independent runs (TRAIN_SEEDS). The policy at the END of training is evaluated; no
  checkpoint is picked by looking at evaluation results.
* Evaluation: the greedy policy of every trained agent plays the SAME 200
  evaluation episodes (seeds EVAL_SEED_OFFSET + 0..199, never used in
  training or tuning). The policy-gradient agents are also evaluated with
  their stochastic policy.
* Statistics: per-run means are summarised with mean, sample sd and a 95%
  t-confidence interval; methods are compared with Welch's t-test
  (Holm-Bonferroni adjusted), see gridrl/stats.py.

Outputs (in results/)
---------------------
  vi.npz                      VI values, residuals, per-sweep policy snapshots
  runs/<method>_seed<k>.npz   learning curves, policy snapshots, final policy
  eval_runs.csv               one row per (method, run)
  summary.csv                 mean, sd and 95% CI over runs (main results table)
  significance.csv            pairwise Welch t-tests between methods

Usage:  python run_experiments.py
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
from gridrl.stats import ci95, holm, welch

RESULTS = "results"
RUNS = os.path.join(RESULTS, "runs")
# training episodes at which the current policy is saved (for the progress videos)
SNAPSHOT_EPISODES = [0, 10, 25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 2500, 3000]

METHOD_LABELS = {
    "vi": "Value Iteration",
    "qlearning": "Q-learning",
    "sarsa": "SARSA",
    "reinforce": "REINFORCE (greedy)",
    "reinforce_stoch": "REINFORCE (stochastic)",
    "actor_critic": "Actor-Critic (greedy)",
    "actor_critic_stoch": "Actor-Critic (stochastic)",
}
PG_METHODS = ("reinforce", "actor_critic")
# pairs of methods compared with Welch's t-test
COMPARISONS = [("qlearning", "sarsa"), ("actor_critic", "reinforce"), ("qlearning", "actor_critic"),
               ("sarsa", "actor_critic"), ("vi", "qlearning"), ("vi", "actor_critic"),
               ("qlearning", "reinforce")]
TEST_METRICS = ("mean_return", "mean_success", "v0_exact")


def eval_row(env, method, seed, policy, train_time, env_steps, extra=None):
    ev = evaluate(env, policy, C.EVAL_EPISODES, C.EVAL_SEED_OFFSET)
    row = {"method": method, "seed": seed, **ev,
           "v0_exact": start_value(env, policy, C.GAMMA),
           "train_time_s": train_time, "env_steps": env_steps}
    row.update(extra or {})
    return row


def main():
    os.makedirs(RUNS, exist_ok=True)
    env = GridWorld()
    rows = []

    # ---------------- Dynamic Programming: Value Iteration ----------------
    vi_times = []
    for rep in range(len(C.TRAIN_SEEDS)):
        vi = value_iteration(env, C.GAMMA, track_policy_value=(rep == 0), **C.VALUE_ITERATION)
        if rep == 0:
            vi0 = vi
        vi_times.append(vi["train_time"])
    np.savez_compressed(os.path.join(RESULTS, "vi.npz"), V=vi0["V"], Q=vi0["Q"],
                        policy=vi0["policy"], deltas=vi0["deltas"], curve=vi0["curve"],
                        snapshots=vi0["snapshots"], times=np.array(vi_times))
    for rep, t in enumerate(vi_times):
        rows.append(eval_row(env, "vi", C.TRAIN_SEEDS[rep], vi0["policy"], t, 0,
                             {"sweeps": vi0["sweeps"]}))
    print(f"VI: {vi0['sweeps']} sweeps, V*(s0) = {vi0['V'][env.start_state]:.3f}, "
          f"time = {np.mean(vi_times)*1000:.1f} ms")

    # ---------------- sample-based methods ----------------
    for method in ("qlearning", "sarsa", "reinforce", "actor_critic"):
        for seed in C.TRAIN_SEEDS:
            if method == "reinforce":
                out = train_reinforce(env, C.TRAIN_EPISODES, seed, curve_every=C.CURVE_EVERY,
                                      snapshot_episodes=SNAPSHOT_EPISODES, **C.REINFORCE)
            elif method == "actor_critic":
                out = train_actor_critic(env, C.TRAIN_EPISODES, seed, curve_every=C.CURVE_EVERY,
                                         snapshot_episodes=SNAPSHOT_EPISODES, **C.ACTOR_CRITIC)
            else:
                hp = C.QLEARNING if method == "qlearning" else C.SARSA
                out = train_td(env, C.TRAIN_EPISODES, seed, method=method,
                               curve_every=C.CURVE_EVERY, snapshot_episodes=SNAPSHOT_EPISODES, **hp)
            snaps = out["snapshots"]
            save = dict(returns=out["returns"], lengths=out["lengths"], successes=out["successes"],
                        curve_x=out["curve_x"], curve=out["curve"], policy=out["policy"],
                        snapshot_episodes=np.array(sorted(snaps)),
                        snapshots=np.array([snaps[k] for k in sorted(snaps)]),
                        train_time=out["train_time"], env_steps=out["env_steps"])
            if method in PG_METHODS:
                save["curve_stochastic"] = out["curve_stochastic"]
                save["policy_stochastic"] = out["policy_stochastic"]
            np.savez_compressed(os.path.join(RUNS, f"{method}_seed{seed}.npz"), **save)

            rows.append(eval_row(env, method, seed, out["policy"], out["train_time"], out["env_steps"]))
            if method in PG_METHODS:
                rows.append(eval_row(env, method + "_stoch", seed, out["policy_stochastic"],
                                     out["train_time"], out["env_steps"]))
            r = rows[-1] if method not in PG_METHODS else rows[-2]
            print(f"{method:10s} seed {seed}: eval return {r['mean_return']:6.2f}, "
                  f"success {r['mean_success']:.2f}, time {out['train_time']:.1f}s")

    # ---------------- write tables ----------------
    fields = list(rows[0].keys()) + ["sweeps"]
    fields = list(dict.fromkeys(fields))
    with open(os.path.join(RESULTS, "eval_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    metrics = ["mean_return", "std_return", "mean_success", "mean_trap", "mean_truncated",
               "mean_coins", "mean_length", "v0_exact", "train_time_s", "env_steps"]
    summary = []
    for method in METHOD_LABELS:
        rs = [r for r in rows if r["method"] == method]
        s = {"method": METHOD_LABELS[method], "runs": len(rs)}
        for m in metrics:
            vals = np.array([r[m] for r in rs], dtype=float)
            s[m], s[m + "_ci"] = ci95(vals)                       # mean and 95% CI half-width
            s[m + "_sd"] = float(vals.std(ddof=1))                # sample sd across runs
            s[m + "_min"], s[m + "_max"] = float(vals.min()), float(vals.max())
        summary.append(s)
    with open(os.path.join(RESULTS, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    # ---------------- significance tests between methods ----------------
    tests = []
    for metric in TEST_METRICS:
        family = []
        for a, b in COMPARISONS:
            xa = [r[metric] for r in rows if r["method"] == a]
            xb = [r[metric] for r in rows if r["method"] == b]
            family.append({"metric": metric, "a": METHOD_LABELS[a].split(" (")[0],
                           "b": METHOD_LABELS[b].split(" (")[0], **welch(xa, xb)})
        for t, p_adj in zip(family, holm([t["p"] for t in family])):   # Holm within each metric
            t["p_holm"] = p_adj
        tests.extend(family)
    with open(os.path.join(RESULTS, "significance.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0].keys()))
        w.writeheader()
        w.writerows(tests)
    print("\nWelch t-tests on mean evaluation return (Holm-adjusted p):")
    for t in tests:
        if t["metric"] == "mean_return":
            print(f"  {t['a']:16s} - {t['b']:16s} diff {t['diff']:+6.2f} "
                  f"[{t['ci_low']:+.2f}, {t['ci_high']:+.2f}]  p_holm = {t['p_holm']:.3g}")

    print("\nMethod                   return        success   coins  length  V(s0)   time(s)")
    for s in summary:
        print(f"{s['method']:24s} {s['mean_return']:6.2f}+-{s['mean_return_sd']:4.2f}  "
              f"{s['mean_success']:.3f}    {s['mean_coins']:.2f}   {s['mean_length']:5.1f}  "
              f"{s['v0_exact']:6.2f}  {s['train_time_s']:.3f}")


if __name__ == "__main__":
    main()
