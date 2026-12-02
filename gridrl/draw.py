"""
Matplotlib helpers to draw the gridworld (map, policies, values, paths).
Used by make_figures.py for the report figures.
"""

import numpy as np
from matplotlib.patches import Circle, FancyArrow, Rectangle

# colours (validated categorical palette + neutral surfaces)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID_LINE = "#d9d8d3"
WALL = "#3d3c39"
TRAP = "#e34948"
GOAL = "#008300"
COIN = "#eda100"
AGENT = "#2a78d6"
START = "#cde2fb"

METHOD_COLORS = {
    "Value Iteration": "#2a78d6",
    "Q-learning": "#eb6834",
    "SARSA": "#1baf7a",
    "REINFORCE": "#eda100",
    "Actor-Critic": "#e87ba4",
}

ARROW = {0: (0, -0.32), 1: (0.32, 0), 2: (0, 0.32), 3: (-0.32, 0)}   # (dx, dy) in plot coords


def setup_axes(ax, env):
    ax.set_xlim(-0.5, env.width - 0.5)
    ax.set_ylim(env.height - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(env.width))
    ax.set_yticks(range(env.height))
    ax.tick_params(length=0, labelsize=7, colors=INK_2)
    for s in ax.spines.values():
        s.set_visible(False)


def draw_map(ax, env, mask=0, values=None, cmap=None, vmin=None, vmax=None, labels=True,
             show_coins=True):
    """Draw cells. If ``values`` (H x W) is given, floor cells are coloured by it."""
    setup_axes(ax, env)
    im = None
    if values is not None:
        masked = np.ma.array(values, mask=np.isnan(values))
        im = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax,
                       extent=(-0.5, env.width - 0.5, env.height - 0.5, -0.5), zorder=0)
    for r in range(env.height):
        for c in range(env.width):
            pos = (r, c)
            face = None
            if pos in env.walls:
                face = WALL
            elif pos in env.traps:
                face = TRAP
            elif pos == env.goal:
                face = GOAL
            elif pos == env.start and values is None:
                face = START
            elif values is None:
                face = SURFACE
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=face or "none",
                                   edgecolor=GRID_LINE, lw=0.8, zorder=1))
            if labels and pos in env.traps:
                ax.text(c, r, "T", ha="center", va="center", color="white", fontsize=9,
                        fontweight="bold", zorder=3)
            if labels and pos == env.goal:
                ax.text(c, r, "G", ha="center", va="center", color="white", fontsize=9,
                        fontweight="bold", zorder=3)
            if labels and pos == env.start:
                ax.text(c, r, "S", ha="center", va="center", color=INK, fontsize=9,
                        fontweight="bold", zorder=3)
    if show_coins:
        for pos, bit in env.coin_bit.items():
            if not (mask & bit):
                r, c = pos
                ax.add_patch(Circle((c, r), 0.22, facecolor=COIN, edgecolor=SURFACE, lw=2, zorder=3))
                if labels:
                    ax.text(c, r, str(bit.bit_length()), ha="center", va="center", fontsize=7,
                            color=INK, fontweight="bold", zorder=4)
    return im


def draw_policy(ax, env, policy_states, mask=0, color=INK, probs=None):
    """Arrows for the greedy action in every non-terminal cell for a given coin mask.
    ``probs`` (optional, S x A) scales arrow opacity by action probability."""
    for r in range(env.height):
        for c in range(env.width):
            if (r, c) in env.walls or (r, c) in env.traps or (r, c) == env.goal:
                continue
            s = env.encode(r, c, mask)
            a = int(policy_states[s])
            dx, dy = ARROW[a]
            alpha = 1.0 if probs is None else 0.25 + 0.75 * float(probs[s, a])
            # cells with a label (start, uncollected coin) get a smaller arrow in the corner
            bit = env.coin_bit.get((r, c), 0)
            busy = (r, c) == env.start or (bit and not mask & bit)
            cx, cy, k = (c + 0.3, r - 0.3, 0.55) if busy else (c, r, 1.0)
            ax.add_patch(FancyArrow(cx - k * dx / 2, cy - k * dy / 2, k * dx, k * dy, width=0.05 * k,
                                    head_width=0.2 * k, head_length=0.14 * k, length_includes_head=True,
                                    color=color, alpha=alpha, zorder=4, lw=0))


def deterministic_path(env_cls, policy_states, max_steps=60, **env_kwargs):
    """Follow the greedy policy with slip disabled; returns list of (r, c, mask)."""
    env = env_cls(slip_prob=0.0, **env_kwargs)
    s = env.reset()
    path = [env.decode(env.state)]
    for _ in range(max_steps):
        _, _, term, trunc, _ = env.step(int(policy_states[env.state]))
        path.append(env.decode(env.state))
        if term or trunc:
            break
    return path


def draw_path(ax, path, color=AGENT):
    xs = [p[1] for p in path]
    ys = [p[0] for p in path]
    ax.plot(xs, ys, color=SURFACE, lw=4.5, zorder=5, solid_capstyle="round")
    ax.plot(xs, ys, color=color, lw=2, zorder=6, solid_capstyle="round")
    ax.add_patch(Circle((xs[-1], ys[-1]), 0.12, facecolor=color, edgecolor=SURFACE, lw=1.5, zorder=7))
