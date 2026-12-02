"""
Create every figure used in the report from the saved results.

Run after tune.py, run_experiments.py and ablations.py.
Output: figures/*.png
Usage:  python make_figures.py
"""

import csv
import glob
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

from gridrl import config as C  # noqa: E402
from gridrl.draw import (AGENT, COIN, GOAL, GRID_LINE, INK, INK_2, METHOD_COLORS, SURFACE, TRAP,  # noqa: E402
                         WALL, deterministic_path, draw_map, draw_path, draw_policy)
from gridrl.env import GridWorld  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # nan-padding of moving averages
FIG = "figures"
RES = "results"
SMOOTH = 100
METHODS = {"qlearning": "Q-learning", "sarsa": "SARSA", "reinforce": "REINFORCE",
           "actor_critic": "Actor-Critic"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID_LINE, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ecebe7",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("wrote", name)


def load_runs(method):
    files = sorted(glob.glob(os.path.join(RES, "runs", f"{method}_seed*.npz")),
                   key=lambda p: int(p.split("seed")[-1].split(".")[0]))
    return [dict(np.load(f)) for f in files]


def read_csv(name):
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f))


def moving_average(x, w):
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    out = (c[w:] - c[:-w]) / w
    return np.concatenate([np.full(w - 1, np.nan), out])


# ---------------------------------------------------------------------------
# 1. Design figures
# ---------------------------------------------------------------------------
def fig_layout(env):
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.grid(False)
    draw_map(ax, env)
    ax.set_title("Coin-Collector Gridworld (8 x 8)")
    handles = [Rectangle((0, 0), 1, 1, fc=c, ec=GRID_LINE) for c in ("#cde2fb", WALL, TRAP, GOAL)]
    handles.append(Line2D([], [], marker="o", ls="", mfc=COIN, mec=COIN, ms=9))
    ax.legend(handles, ["Start", "Wall", "Trap (-10, ends)", "Goal (+10, ends)", "Coin (+3, once)"],
              loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=7.5, handlelength=1.2)
    save(fig, "fig01_layout.png")


def fig_transition_diagram(env):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1, 1.5]})
    for ax in axes:
        ax.grid(False)
        ax.set_axis_off()

    # (a) slip dynamics for action "Up"
    ax = axes[0]
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.3, 1.7)
    ax.set_aspect("equal")
    ax.set_title("(a) Transition model for action Up")
    for (x, y) in [(0, 0), (0, 1), (-1, 0), (1, 0)]:
        ax.add_patch(Rectangle((x - 0.45, y - 0.45), 0.9, 0.9, fc=SURFACE, ec=GRID_LINE, lw=1))
    ax.add_patch(Circle((0, 0), 0.18, fc=AGENT, ec=SURFACE, lw=2, zorder=3))
    ax.text(0, -0.35, "s", ha="center", va="center", color=INK_2)
    for (x, y, p, lab) in [(0, 1, f"{1 - C.SLIP_PROB:.2f}", "intended"), (-1, 0, f"{C.SLIP_PROB / 2:.2f}", "slip left"),
                           (1, 0, f"{C.SLIP_PROB / 2:.2f}", "slip right")]:
        ax.add_patch(FancyArrowPatch((0, 0), (x * 0.75, y * 0.75), arrowstyle="-|>", mutation_scale=14,
                                     color=INK, lw=1.6, zorder=4))
        ax.text(x * 1.0, y * 1.0 + 0.02, p, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(x * 1.0, y * 1.0 - 0.25, lab, ha="center", va="center", fontsize=7.5, color=INK_2)
    ax.text(0, -1.1, "Blocked moves (wall / border): agent stays, reward -0.6",
            ha="center", fontsize=7.5, color=INK_2)

    # (b) coin-mask lattice
    ax = axes[1]
    ax.set_title("(b) Coin-mask part of the state (bits = coins 3,2,1)")
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(-0.4, 3.0)
    levels = {0: [0], 1: [1, 2, 4], 2: [3, 5, 6], 3: [7]}
    pos = {}
    for lvl, masks in levels.items():
        for i, m in enumerate(masks):
            pos[m] = (lvl, 1.3 + (i - (len(masks) - 1) / 2) * 0.95)
    for m in range(8):
        for k in range(3):
            if not m & (1 << k):
                m2 = m | (1 << k)
                (x1, y1), (x2, y2) = pos[m], pos[m2]
                ax.add_patch(FancyArrowPatch((x1 + 0.22, y1), (x2 - 0.22, y2), arrowstyle="-|>",
                                             mutation_scale=9, color=INK_2, lw=0.9, shrinkA=2, shrinkB=2))
    for m, (x, y) in pos.items():
        ax.add_patch(FancyBboxPatch((x - 0.2, y - 0.16), 0.4, 0.32, boxstyle="round,pad=0.02",
                                    fc="#cde2fb" if m not in (0, 7) else ("#86b6ef" if m == 7 else SURFACE),
                                    ec=INK_2, lw=0.8, zorder=3))
        ax.text(x, y, format(m, "03b"), ha="center", va="center", fontsize=8.5, family="monospace", zorder=4)
    for lvl in range(4):
        ax.text(lvl, -0.25, f"{lvl} coin{'s' if lvl != 1 else ''}", ha="center", fontsize=8, color=INK_2)
    ax.text(1.5, 2.75, "Entering coin k for the first time sets its bit and gives +3",
            ha="center", fontsize=8, color=INK_2)
    save(fig, "fig02_transition_diagram.png")


def fig_flowchart():
    fig, ax = plt.subplots(figsize=(7.2, 9.4))
    ax.set_axis_off()
    ax.grid(False)
    ax.set_xlim(0.3, 10.2)
    ax.set_ylim(0, 13.2)

    def box(x, y, text, w=5.7, h=0.62, kind="proc"):
        if kind == "dec":
            pts = [(x, y + h * 0.85), (x + w / 2, y), (x, y - h * 0.85), (x - w / 2, y)]
            ax.add_patch(Polygon(pts, closed=True, fc="#fdf3dc", ec=INK_2, lw=1))
        else:
            fc = {"proc": SURFACE, "term": "#cde2fb", "out": "#d8efe2"}[kind]
            ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05",
                                        fc=fc, ec=INK_2, lw=1))
        ax.text(x, y, text, ha="center", va="center", fontsize=8.2)

    def arrow(p, q, label=None, lx=0.15, ly=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=INK_2, lw=1))
        if label:
            ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=7.5, color=INK_2)

    X = 4.2
    box(X, 12.7, "reset(): agent on S, coin_mask = 000, t = 0", kind="term")
    box(X, 11.75, "Agent chooses action a in {Up, Right, Down, Left}")
    box(X, 10.8, "Sample direction: a (p=0.90), left of a (0.05), right of a (0.05)")
    box(X, 9.85, "reward = -0.1 (step cost); target = neighbour cell")
    box(X, 8.75, "target is wall / border?", w=4.2, kind="dec")
    box(8.75, 8.75, "stay in place\nreward += -0.5", w=2.6, h=0.8)
    box(X, 7.5, "coin in cell and bit not set?", w=4.4, kind="dec")
    box(8.75, 7.5, "set bit, remove coin\nreward += +3", w=2.6, h=0.8)
    box(X, 6.25, "cell is Goal?", w=3.2, kind="dec")
    box(8.75, 6.25, "reward += +10\nterminated = True", w=2.6, h=0.8)
    box(X, 5.0, "cell is Trap?", w=3.2, kind="dec")
    box(8.75, 5.0, "reward += -10\nterminated = True", w=2.6, h=0.8)
    box(X, 3.85, "t = t + 1;  truncated = (t >= 100) and not terminated")
    box(X, 2.9, "return (s', reward, terminated, truncated, info)", kind="out")
    box(X, 1.75, "terminated or truncated?", w=4.0, kind="dec")
    box(X, 0.55, "Episode ends -> reset()", kind="term")

    arrow((X, 12.39), (X, 12.06))
    arrow((X, 11.44), (X, 11.11))
    arrow((X, 10.49), (X, 10.16))
    arrow((X, 9.54), (X, 9.28))
    arrow((X + 2.1, 8.75), (8.75 - 1.3, 8.75), "yes", lx=-0.2, ly=0.12)
    arrow((X, 8.22), (X, 8.03), "no", lx=0.12)
    arrow((8.75, 8.35), (X + 1.5, 7.75))
    arrow((X + 2.2, 7.5), (8.75 - 1.3, 7.5), "yes", lx=-0.25, ly=0.12)
    arrow((X, 6.97), (X, 6.78), "no", lx=0.12)
    arrow((8.75, 7.1), (X + 1.0, 6.5))
    arrow((X + 1.6, 6.25), (8.75 - 1.3, 6.25), "yes", lx=-0.4, ly=0.12)
    arrow((X, 5.72), (X, 5.53), "no", lx=0.12)
    arrow((X + 1.6, 5.0), (8.75 - 1.3, 5.0), "yes", lx=-0.4, ly=0.12)
    arrow((8.75, 5.85), (8.3, 5.4))
    arrow((X, 4.47), (X, 4.16), "no", lx=0.12)
    arrow((8.75, 4.6), (X + 2.88, 3.95))
    arrow((X, 3.54), (X, 3.21))
    arrow((X, 2.59), (X, 2.28))
    arrow((X, 1.22), (X, 0.86), "yes", lx=0.12)
    # loop back to "choose action"
    ax.plot([X - 2.0, 0.6], [1.75, 1.75], color=INK_2, lw=1)
    ax.plot([0.6, 0.6], [1.75, 11.75], color=INK_2, lw=1)
    ax.add_patch(FancyArrowPatch((0.6, 11.75), (X - 2.9, 11.75), arrowstyle="-|>", mutation_scale=11, color=INK_2, lw=1))
    ax.text(0.68, 6.5, "no: next step", rotation=90, fontsize=7.5, color=INK_2, va="center")
    ax.set_title("Environment logic: one call to step(a)")
    save(fig, "fig03_flowchart.png")


# ---------------------------------------------------------------------------
# 2. Convergence
# ---------------------------------------------------------------------------
def fig_vi_convergence(vi):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    sweeps = np.arange(1, len(vi["deltas"]) + 1)
    axes[0].semilogy(sweeps, vi["deltas"], color=METHOD_COLORS["Value Iteration"])
    axes[0].axhline(C.VALUE_ITERATION["theta"], color=INK_2, lw=1, ls="--")
    axes[0].text(sweeps[-1], C.VALUE_ITERATION["theta"] * 2.5, "stop: theta = 1e-8", ha="right", fontsize=8, color=INK_2)
    axes[0].set_xlabel("Sweep")
    axes[0].set_ylabel("Bellman residual  max |V_k+1 - V_k|")
    axes[0].set_title("(a) Value Iteration residual")
    axes[1].plot(sweeps, vi["curve"], color=METHOD_COLORS["Value Iteration"])
    axes[1].axhline(vi["V"][GridWorld().start_state], color=INK_2, lw=1, ls="--")
    axes[1].set_xlabel("Sweep")
    axes[1].set_ylabel("Exact V of greedy policy at start")
    axes[1].set_title("(b) Quality of the greedy policy per sweep")
    axes[1].set_ylim(-60, 15)
    save(fig, "fig04_vi_convergence.png")


def ci_band(Y):
    """Mean and 95% t-confidence half-width over runs (axis 0), ignoring NaN padding."""
    n = Y.shape[0]
    m = np.nanmean(Y, 0)
    half = stats.t.ppf(0.975, n - 1) * np.nanstd(Y, 0, ddof=1) / np.sqrt(n)
    return m, half


def fig_learning_curves(runs, v_star):
    n = len(runs["qlearning"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    ax = axes[0]
    for key, label in METHODS.items():
        R = np.array([moving_average(r["returns"], SMOOTH) for r in runs[key]])
        x = np.arange(1, R.shape[1] + 1)
        m, h = ci_band(R)
        ax.plot(x, m, color=METHOD_COLORS[label], label=label)
        ax.fill_between(x, m - h, m + h, color=METHOD_COLORS[label], alpha=0.18, lw=0)
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"Training return ({SMOOTH}-episode moving avg.)")
    ax.set_title("(a) Return during training (with exploration)")
    ax.legend(loc="lower right", fontsize=8)

    ax = axes[1]
    for key, label in METHODS.items():
        Y = np.array([r["curve"] for r in runs[key]])
        x = runs[key][0]["curve_x"]
        m, h = ci_band(Y)
        ax.plot(x, m, color=METHOD_COLORS[label], label=label)
        ax.fill_between(x, m - h, m + h, color=METHOD_COLORS[label], alpha=0.18, lw=0)
    ax.axhline(v_star, color=METHOD_COLORS["Value Iteration"], lw=1.2, ls="--", label="Value Iteration optimum")
    ax.set_ylim(-60, 16)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Exact V of greedy policy at start")
    ax.set_title(f"(b) Greedy-policy value (mean, 95% CI, {n} runs)")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "fig05_learning_curves.png")


def fig_success_curves(runs):
    n = len(runs["qlearning"])
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for key, label in METHODS.items():
        S = np.array([moving_average(r["successes"], SMOOTH) for r in runs[key]]) * 100
        x = np.arange(1, S.shape[1] + 1)
        m, h = ci_band(S)
        ax.plot(x, m, color=METHOD_COLORS[label], label=label)
        ax.fill_between(x, m - h, m + h, color=METHOD_COLORS[label], alpha=0.18, lw=0)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Goal reached (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Training success rate ({SMOOTH}-episode moving avg., mean and 95% CI of {n} runs)",
                 fontsize=9)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "fig06_success_curves.png")


def fig_pg_runs(runs):
    """Every individual run of both policy-gradient methods."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for ax, key, label, tag in [(axes[0], "reinforce", "REINFORCE", "a"), (axes[1], "actor_critic", "Actor-Critic", "b")]:
        n_ok = 0
        for r in runs[key]:
            ok = r["curve"][-1] > 0
            n_ok += ok
            ax.plot(r["curve_x"], r["curve"], color=METHOD_COLORS[label] if ok else INK_2,
                    lw=1.2, ls="-" if ok else "--", alpha=0.85)
        ax.set_title(f"({tag}) {label}: {n_ok} of {len(runs[key])} runs reach the goal", fontsize=9.5)
        ax.set_xlabel("Training episode")
        ax.set_ylim(-60, 16)
    axes[0].set_ylabel("Exact V of greedy policy at start")
    handles = [Line2D([], [], color=INK, lw=1.4), Line2D([], [], color=INK_2, lw=1.4, ls="--")]
    axes[1].legend(handles, ["run that reaches the goal", "run stuck at the trap optimum"],
                   loc="lower right", fontsize=8)
    save(fig, "fig07_pg_runs.png")


# ---------------------------------------------------------------------------
# 3. Evaluation comparison
# ---------------------------------------------------------------------------
def fig_eval_comparison(summary):
    labels = ["Value Iteration", "Q-learning", "SARSA", "REINFORCE (greedy)", "Actor-Critic (greedy)"]
    rows = {r["method"]: r for r in summary}
    n = int(float(rows["Q-learning"]["runs"]))
    colors = [METHOD_COLORS[l.split(" (")[0]] for l in labels]
    short = ["Value\nIter.", "Q-\nlearn.", "SARSA", "REIN-\nFORCE", "Actor-\nCritic"]
    panels = [("mean_return", "Avg. total reward / episode", 1, "{:.2f}"),
              ("mean_success", "Goal-reaching rate (%)", 100, "{:.1f}"),
              ("train_time_s", "Training time (s, log scale)", 1, "{:.3g}"),
              ("env_steps", "Environment steps used", 1e-3, "{:.0f}k")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for ax, (key, title, scale, fmt) in zip(axes, panels):
        vals = np.array([float(rows[l][key]) for l in labels]) * scale
        cis = np.array([float(rows[l][key + "_ci"]) for l in labels]) * scale
        x = np.arange(len(labels))
        ax.bar(x, vals, width=0.66, color=colors, edgecolor=SURFACE, lw=2)
        ax.errorbar(x, vals, yerr=cis, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for xi, v, c in zip(x, vals, cis):
            y = v * 1.25 if key == "train_time_s" else max(v, 0) + c + (vals.max() * 0.02)
            ax.text(xi, y, fmt.format(v) if v else "0", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=7.5)
        ax.set_title(title, fontsize=9, pad=12)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.14)
        if key == "train_time_s":
            ax.set_yscale("log")
            ax.set_ylim(1e-3, 20)
    fig.suptitle(f"Evaluation on {C.EVAL_EPISODES} held-out episodes (mean and 95% CI over {n} runs)",
                 fontweight="bold", y=1.04)
    save(fig, "fig08_eval_comparison.png")


# ---------------------------------------------------------------------------
# 4. Learned policies / values
# ---------------------------------------------------------------------------
def fig_value_heatmap(env, vi):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4))
    for ax, mask, title in [(axes[0], 0, "no coins collected (mask 000)"),
                            (axes[1], 0b110, "coins 2 and 3 collected (mask 110)")]:
        ax.grid(False)
        vals = np.full((env.height, env.width), np.nan)
        for r in range(env.height):
            for c in range(env.width):
                if (r, c) not in env.walls and (r, c) not in env.traps and (r, c) != env.goal:
                    vals[r, c] = vi["V"][env.encode(r, c, mask)]
        im = draw_map(ax, env, mask=mask, values=vals, cmap="Blues", vmin=-2, vmax=16, labels=True)
        for r in range(env.height):
            for c in range(env.width):
                if not np.isnan(vals[r, c]):
                    ax.text(c, r + 0.32, f"{vals[r, c]:.1f}", ha="center", va="center", fontsize=6,
                            color="white" if vals[r, c] > 9 else INK)
        draw_policy(ax, env, vi["policy"].argmax(1), mask=mask, color=INK)
        ax.set_title(f"V*(s) and greedy policy,\n{title}", fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.75, label="Optimal state value V*(s)")
    save(fig, "fig09_value_heatmap.png")


def fig_policies(env, vi, runs):
    rf_vals = [r["curve"][-1] for r in runs["reinforce"]]
    good, bad = int(np.argmax(rf_vals)), int(np.argmin(rf_vals))
    panels = [("Value Iteration", vi["policy"].argmax(1), None),
              ("Q-learning (seed 0)", runs["qlearning"][0]["policy"].argmax(1), None),
              ("SARSA (seed 0)", runs["sarsa"][0]["policy"].argmax(1), None),
              ("Actor-Critic (seed 0)", runs["actor_critic"][0]["policy"].argmax(1),
               runs["actor_critic"][0]["policy_stochastic"]),
              (f"REINFORCE (seed {C.TRAIN_SEEDS[good]})", runs["reinforce"][good]["policy"].argmax(1),
               runs["reinforce"][good]["policy_stochastic"]),
              (f"REINFORCE (seed {C.TRAIN_SEEDS[bad]}, failed)", runs["reinforce"][bad]["policy"].argmax(1),
               runs["reinforce"][bad]["policy_stochastic"])]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.6))
    for ax, (title, pol, probs) in zip(axes.flat, panels):
        ax.grid(False)
        draw_map(ax, env)
        draw_policy(ax, env, pol, mask=0, color=INK_2, probs=probs)
        path = deterministic_path(GridWorld, pol)
        color = METHOD_COLORS[title.split(" (")[0]]
        draw_path(ax, path, color=color)
        ax.set_title(title, fontsize=9.5)
    fig.suptitle("Greedy policy at coin mask 000 (arrows) and the path it produces without slipping (line)",
                 fontweight="bold", y=0.96)
    save(fig, "fig10_policies.png")


# ---------------------------------------------------------------------------
# 5. Sensitivity and ablations
# ---------------------------------------------------------------------------
def _heatmap(ax, rs, row_key, col_key, title, xlabel, ylabel):
    a_vals = sorted({float(r[row_key]) for r in rs})
    b_vals = sorted({float(r[col_key]) for r in rs})
    M = np.zeros((len(a_vals), len(b_vals)))
    for r in rs:
        M[a_vals.index(float(r[row_key])), b_vals.index(float(r[col_key]))] = float(r["mean_v0"])
    im = ax.imshow(M, cmap="RdBu", vmin=-12, vmax=12, aspect="auto")
    for i in range(len(a_vals)):
        for j in range(len(b_vals)):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(M[i, j]) > 8 else INK)
    ax.set_xticks(range(len(b_vals)))
    ax.set_xticklabels([f"{b:g}" for b in b_vals])
    ax.set_yticks(range(len(a_vals)))
    ax.set_yticklabels([f"{a:g}" for a in a_vals])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9.5)
    ax.grid(False)
    return im


def fig_tuning(tuning):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 3.8), gridspec_kw={"width_ratios": [1, 1.1, 0.95], "wspace": 0.42})
    ax = axes[0]
    for key, label in [("qlearning", "Q-learning"), ("sarsa", "SARSA")]:
        rs = [r for r in tuning if r["method"] == key]
        x = [float(r["alpha"]) for r in rs]
        y = [float(r["mean_v0"]) for r in rs]
        sd = [float(r["std_v0"]) for r in rs]
        ax.errorbar(x, y, yerr=sd, color=METHOD_COLORS[label], marker="o", ms=6, capsize=3, label=label)
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.5])
    ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5"])
    ax.set_xlabel("Learning rate alpha")
    ax.set_ylabel("Exact V(s0) after training")
    ax.set_title("(a) TD learning-rate sensitivity", fontsize=9.5)
    ax.legend(loc="lower left")
    _heatmap(axes[1], [r for r in tuning if r["method"] == "reinforce"], "alpha_theta", "entropy_beta",
             "(b) REINFORCE: mean V(s0)", "Entropy weight beta", "Policy step size alpha_theta")
    im = _heatmap(axes[2], [r for r in tuning if r["method"] == "actor_critic"], "alpha_theta", "alpha_w",
                  "(c) Actor-Critic: mean V(s0)", "Critic step size alpha_w",
                  "Actor step size alpha_theta")
    fig.colorbar(im, ax=axes[1:], label="V(s0)", shrink=0.9)
    save(fig, "fig11_tuning.png")


NAME = {"vi": "Value Iteration", "qlearning": "Q-learning", "sarsa": "SARSA", "reinforce": "REINFORCE",
        "actor_critic": "Actor-Critic"}


def fig_ablations(abl):
    def get(study, method=None):
        return [r for r in abl if r["study"] == study and (method is None or r["method"] == method)]

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    w = 0.38
    # (a) state representation: grouped bars, one group per method
    ax = axes[0]
    rows = get("state")
    methods = list(dict.fromkeys(r["method"] for r in rows))
    for k, setting in enumerate(["full (pos + coins)", "position only"]):
        rs = [next(r for r in rows if r["method"] == m and r["setting"] == setting) for m in methods]
        vals = [float(r["mean_return"]) for r in rs]
        sds = [float(r["mean_return_sd"]) for r in rs]
        xs = np.arange(len(methods)) + (k - 0.5) * w
        cols = [METHOD_COLORS[NAME[m]] for m in methods]
        ax.bar(xs, vals, width=w, color=cols, edgecolor=SURFACE, lw=2,
               hatch=None if k == 0 else "////", alpha=1.0 if k == 0 else 0.55)
        ax.errorbar(xs, vals, yerr=sds, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
        for xi, v in zip(xs, vals):
            ax.text(xi, max(v, 0) + 0.5, f"{v:.1f}", ha="center", fontsize=7)
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([NAME[m] for m in methods], fontsize=8)
    handles = [Rectangle((0, 0), 1, 1, fc="#b9b8b3", ec=SURFACE),
               Rectangle((0, 0), 1, 1, fc="#b9b8b3", ec=SURFACE, hatch="////", alpha=0.55)]
    ax.legend(handles, ["full state (position + coin mask)", "position only"], fontsize=7.5, loc="lower left")
    ax.set_ylabel("Avg. evaluation return")
    ax.set_title("(a) State representation (mean, error bars: sd over runs)", fontsize=9.5)
    ax.grid(axis="x", visible=False)

    # (b) reward design
    ax = axes[1]
    rows = get("reward")
    settings = list(dict.fromkeys(r["setting"] for r in rows))
    for k, (m, label) in enumerate([("vi", "Value Iteration"), ("qlearning", "Q-learning")]):
        coins = [float(next(r for r in rows if r["setting"] == s and r["method"] == m)["mean_coins"]) for s in settings]
        xs = np.arange(len(settings)) + (k - 0.5) * w
        ax.bar(xs, coins, width=w, color=METHOD_COLORS[label], edgecolor=SURFACE, lw=2, label=label)
        for xi, cv in zip(xs, coins):
            ax.text(xi, cv + 0.05, f"{cv:.2f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(len(settings)))
    ax.set_xticklabels([t.replace(" ", "\n", 1) for t in settings], fontsize=7.5)
    ax.set_ylabel("Coins collected per episode")
    ax.set_ylim(0, 2.9)
    ax.set_title("(b) Reward design: coins collected", fontsize=9.5)
    ax.legend(loc="upper right", fontsize=7.5)
    ax.grid(axis="x", visible=False)

    # (c) slip probability
    ax = axes[2]
    rows = get("slip")
    jitter = {"vi": -0.006, "qlearning": -0.002, "sarsa": 0.002, "actor_critic": 0.006}
    for m in ("vi", "qlearning", "sarsa", "actor_critic"):
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        p = np.array([float(r["setting"].split("=")[1]) for r in rs])
        y = [float(r["mean_return"]) for r in rs]
        sd = [float(r["mean_return_sd"]) for r in rs]
        ax.errorbar(p + jitter[m], y, yerr=sd, color=METHOD_COLORS[NAME[m]], marker="o", ms=5, capsize=3,
                    label=NAME[m])
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel("Slip probability")
    ax.set_ylabel("Avg. evaluation return")
    ax.set_title("(c) Environment stochasticity", fontsize=9.5)
    ax.legend(loc="lower left", fontsize=7.5)
    save(fig, "fig12_ablations.png")


def main():
    env = GridWorld()
    vi = dict(np.load(os.path.join(RES, "vi.npz")))
    runs = {k: load_runs(k) for k in METHODS}
    summary = read_csv("summary.csv")
    v_star = float(vi["V"][env.start_state])

    fig_layout(env)
    fig_transition_diagram(env)
    fig_flowchart()
    fig_vi_convergence(vi)
    fig_learning_curves(runs, v_star)
    fig_success_curves(runs)
    fig_pg_runs(runs)
    fig_eval_comparison(summary)
    fig_value_heatmap(env, vi)
    fig_policies(env, vi, runs)
    fig_tuning(read_csv("tuning.csv"))
    fig_ablations(read_csv("ablations.csv"))


if __name__ == "__main__":
    main()
