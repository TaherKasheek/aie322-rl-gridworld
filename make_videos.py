"""
Record videos of the agents (run after run_experiments.py).

1. Training-progress videos -- media/training_<method>.gif / .mp4
   The policy saved at checkpoints during training (episode 0, 10, 25, ...,
   3000; for Value Iteration: sweep 1, 2, 5, ...) plays the SAME evaluation
   episode. The side panel shows the training episode, the live return and a
   mini learning curve, so you can watch the agent improve over its lifetime.
2. Final comparison -- media/final_comparison.gif / .mp4
   The four trained agents play the same episode side by side.

Usage:  python make_videos.py            (headless, no window needed)
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")      # render off-screen
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from gridrl import config as C  # noqa: E402
from gridrl.env import GridWorld  # noqa: E402
from gridrl.render import Renderer  # noqa: E402
from gridrl.video import save_gif, save_mp4  # noqa: E402

MEDIA = "media"
FPS = 10
EPISODE_SEED = C.EVAL_SEED_OFFSET + 3      # one fixed held-out episode used for every checkpoint
MAX_SHOWN_STEPS = 40                       # long (bad) early episodes are cut in the video
COLORS = {"vi": "#2a78d6", "qlearning": "#eb6834", "sarsa": "#1baf7a", "reinforce": "#eda100",
          "actor_critic": "#e87ba4"}
NAMES = {"vi": "Value Iteration", "qlearning": "Q-learning", "sarsa": "SARSA", "reinforce": "REINFORCE",
         "actor_critic": "Actor-Critic"}


def as_policy_fn(snapshot, rng):
    """Snapshot is either greedy actions (S,) or action probabilities (S, A)."""
    snapshot = np.asarray(snapshot)
    if snapshot.ndim == 1:
        return (lambda s: int(snapshot[s])), snapshot
    return (lambda s: int(rng.choice(snapshot.shape[1], p=snapshot[s]))), snapshot.argmax(axis=1)


def play_checkpoint(env, rend, policy_fn, arrows, header, info_lines, curve, frames, outcome_hold=6):
    """Play one episode with a checkpoint policy and append the frames."""
    env.reset(seed=EPISODE_SEED)
    total, t, trail, outcome = 0.0, 0, [env.decode(env.state)[:2]], "running"
    for _ in range(int(FPS * 0.9)):                     # short title card
        rend.draw(env.state, arrows, header, info_lines + ["", "Policy before the episode"], curve)
        frames.append(rend.to_image())
    while True:
        _, r, term, trunc, info = env.step(policy_fn(env.state))
        total += r
        t += 1
        trail = (trail + [env.decode(env.state)[:2]])[-12:]
        if term:
            outcome = "GOAL reached" if info["event"] == "goal" else "fell into a TRAP"
        elif trunc:
            outcome = "time limit (100 steps)"
        lines = info_lines + ["", f"Step {t}   return {total:+.1f}", f"Coins {info['coins']}/3",
                              f"Outcome: {outcome}"]
        rend.draw(env.state, arrows, header, lines, curve, trail)
        frames.append(rend.to_image())
        if term or trunc:
            break
        if t >= MAX_SHOWN_STEPS:
            outcome = f"cut after {MAX_SHOWN_STEPS} steps in video"
            lines[-1] = f"Outcome: {outcome}"
            rend.draw(env.state, arrows, header, lines, curve, trail)
            frames.append(rend.to_image())
            break
    frames.extend([frames[-1]] * outcome_hold)


def training_video(method, seed=0, tag=None):
    env = GridWorld()
    rend = Renderer(env, cell=60, panel=310)
    rng = np.random.default_rng(0)
    frames = []
    if method == "vi":
        vi = np.load(os.path.join("results", "vi.npz"))
        snaps, curve_y = vi["snapshots"], vi["curve"]
        xs = np.arange(1, len(curve_y) + 1)
        checkpoints = [k for k in (1, 2, 3, 5, 8, 10, 15, 20, 30, 45, len(xs)) if k <= len(xs)]
        for k in checkpoints:
            fn, arrows = as_policy_fn(snaps[k - 1], rng)
            curve = dict(x=xs, y=curve_y, current_x=k, y_ref=curve_y[-1], color=COLORS[method],
                         label="V(s0) of greedy policy vs sweep", ylim=(-60, 15))
            play_checkpoint(env, rend, fn, arrows, "Value Iteration",
                            [f"Sweep {k} / {len(xs)}", f"V(s0) = {curve_y[k - 1]:+.2f}"], curve, frames)
    else:
        run = np.load(os.path.join("results", "runs", f"{method}_seed{seed}.npz"))
        cx, cy = run["curve_x"], run["curve"]
        v_star = float(np.load(os.path.join("results", "vi.npz"))["curve"][-1])
        for ep, snap in zip(run["snapshot_episodes"], run["snapshots"]):
            fn, arrows = as_policy_fn(snap, rng)
            v_now = float(np.interp(ep, cx, cy))
            lines = [f"Training episode {ep} / {C.TRAIN_EPISODES}", f"run (seed) {seed}",
                     f"V(s0) = {v_now:+.2f}"]
            curve = dict(x=cx, y=cy, current_x=ep, y_ref=v_star, color=COLORS[method],
                         label="V(s0) of greedy policy vs episode", ylim=(-60, 15))
            play_checkpoint(env, rend, fn, arrows, NAMES[method], lines, curve, frames)
    name = f"training_{tag or method}"
    save_gif(frames, os.path.join(MEDIA, name + ".gif"), FPS)
    save_mp4(frames, os.path.join(MEDIA, name + ".mp4"), FPS)
    print(f"wrote {name} ({len(frames)} frames)")


def header_font(size=20):
    for name in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def final_comparison(reinforce_seed):
    """The five trained agents play the same held-out episode side by side (3 x 2 grid)."""
    policies = {"vi": np.load(os.path.join("results", "vi.npz"))["policy"].argmax(1)}
    for m, seed in (("qlearning", 0), ("sarsa", 0), ("actor_critic", 0), ("reinforce", reinforce_seed)):
        policies[m] = np.load(os.path.join("results", "runs", f"{m}_seed{seed}.npz"))["policy"].argmax(1)
    envs = {m: GridWorld() for m in policies}
    rends = {m: Renderer(envs[m], cell=46, panel=210) for m in policies}
    state = {m: dict(total=0.0, t=0, done=False, outcome="running", trail=[]) for m in policies}
    for m, e in envs.items():
        e.reset(seed=EPISODE_SEED)
        state[m]["trail"] = [e.decode(e.state)[:2]]
    frames = []
    for _ in range(60):
        tiles = []
        for m, e in envs.items():
            st = state[m]
            if not st["done"]:
                _, r, term, trunc, info = e.step(int(policies[m][e.state]))
                st["total"] += r
                st["t"] += 1
                st["coins"] = info["coins"]
                st["trail"] = (st["trail"] + [e.decode(e.state)[:2]])[-12:]
                if term or trunc:
                    st["done"] = True
                    st["outcome"] = {"goal": "GOAL", "trap": "TRAP"}.get(info["event"], "time limit")
            rends[m].draw(e.state, policies[m], NAMES[m],
                          [f"Step {st['t']}", f"Return {st['total']:+.1f}", f"Coins {st.get('coins', 0)}/3",
                           f"Outcome: {st['outcome']}"], trail=st["trail"])
            tiles.append(rends[m].to_image())
        w, h = tiles[0].size
        canvas = Image.new("RGB", (3 * w, 2 * h + 34), (252, 252, 251))
        ImageDraw.Draw(canvas).text((12, 6), "Trained agents playing the same held-out episode",
                                    fill=(11, 11, 11), font=header_font())
        for i, tile in enumerate(tiles):
            canvas.paste(tile, ((i % 3) * w, 34 + (i // 3) * h))
        note = ImageDraw.Draw(canvas)
        note.text((2 * w + 20, 34 + h + 30), "Same evaluation episode for every agent:",
                  fill=(82, 81, 78), font=header_font(16))
        note.text((2 * w + 20, 34 + h + 56), "the random slips are identical, so",
                  fill=(82, 81, 78), font=header_font(16))
        note.text((2 * w + 20, 34 + h + 82), "differences come from the policies.",
                  fill=(82, 81, 78), font=header_font(16))
        frames.append(canvas)
        if all(s["done"] for s in state.values()):
            break
    frames.extend([frames[-1]] * 15)
    save_gif(frames, os.path.join(MEDIA, "final_comparison.gif"), 6)
    save_mp4(frames, os.path.join(MEDIA, "final_comparison.mp4"), 6)
    print(f"wrote final_comparison ({len(frames)} frames)")


def main():
    os.makedirs(MEDIA, exist_ok=True)
    # best and worst REINFORCE runs (by final exact V(s0)) are both shown
    rf = {s: float(np.load(os.path.join("results", "runs", f"reinforce_seed{s}.npz"))["curve"][-1])
          for s in C.TRAIN_SEEDS}
    best, worst = max(rf, key=rf.get), min(rf, key=rf.get)
    training_video("vi")
    training_video("qlearning", seed=0)
    training_video("sarsa", seed=0)
    training_video("reinforce", seed=best)
    training_video("reinforce", seed=worst, tag="reinforce_failed_run")
    training_video("actor_critic", seed=0)
    final_comparison(best)


if __name__ == "__main__":
    main()
