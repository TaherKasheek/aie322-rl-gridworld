"""
Live Pygame demo.

Watch a trained agent (needs results from run_experiments.py):
    python play.py --method qlearning            # vi | qlearning | sarsa | reinforce | actor_critic
    python play.py --method reinforce --seed 2 --episodes 5 --fps 6

Play the game yourself with the arrow keys:
    python play.py --human

Keys: SPACE pause/resume, R restart episode, ESC quit.
"""

import argparse
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pygame  # noqa: E402

from gridrl import config as C  # noqa: E402
from gridrl.env import ACTION_NAMES, GridWorld  # noqa: E402
from gridrl.render import Renderer  # noqa: E402

NAMES = {"vi": "Value Iteration", "qlearning": "Q-learning", "sarsa": "SARSA", "reinforce": "REINFORCE",
         "actor_critic": "Actor-Critic"}
KEYS = {pygame.K_UP: 0, pygame.K_RIGHT: 1, pygame.K_DOWN: 2, pygame.K_LEFT: 3}


def load_policy(method, seed):
    if method == "vi":
        return np.load(os.path.join("results", "vi.npz"))["policy"].argmax(1)
    path = os.path.join("results", "runs", f"{method}_seed{seed}.npz")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found - run `python run_experiments.py` first.")
    return np.load(path)["policy"].argmax(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=list(NAMES), default="qlearning")
    ap.add_argument("--seed", type=int, default=0, help="which training run to load")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--fps", type=float, default=5)
    ap.add_argument("--human", action="store_true", help="play with the arrow keys")
    ap.add_argument("--no-arrows", action="store_true", help="hide the policy arrows")
    args = ap.parse_args()

    env = GridWorld()
    policy = None if args.human else load_policy(args.method, args.seed)
    title = "You (arrow keys)" if args.human else NAMES[args.method]
    rend = Renderer(env, window=True, caption=f"Coin-Collector Gridworld - {title}")
    clock = pygame.time.Clock()

    episode, paused = 0, False
    while episode < args.episodes:
        env.reset(seed=C.EVAL_SEED_OFFSET + episode)
        total, t, trail, outcome, done = 0.0, 0, [env.decode(env.state)[:2]], "running", False
        while True:
            action = None
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    rend.close()
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_r:
                        done, outcome = True, "restarted"
                        episode -= 1
                    elif args.human and event.key in KEYS and not done:
                        action = KEYS[event.key]
            if not done and not paused:
                if not args.human:
                    action = int(policy[env.state])
                if action is not None:
                    _, r, term, trunc, info = env.step(action)
                    total += r
                    t += 1
                    trail = (trail + [env.decode(env.state)[:2]])[-12:]
                    if term or trunc:
                        done = True
                        outcome = {"goal": "GOAL!", "trap": "TRAP"}.get(info["event"], "time limit")
                    last = f"Last action: {ACTION_NAMES[action]}" + (" (slipped)" if info["slipped"] else "")
            lines = [f"Episode {episode + 1} / {args.episodes}", f"Step {t}   return {total:+.1f}",
                     f"Coins {bin(env.decode(env.state)[2]).count('1')}/3", f"Outcome: {outcome}"]
            if t:
                lines.append(last)
            lines += ["", "SPACE pause   R restart   ESC quit"]
            rend.draw(env.state, None if (args.human or args.no_arrows) else policy, title, lines, trail=trail)
            clock.tick(args.fps if not args.human else 30)
            if done:
                pygame.time.wait(1200)
                break
        episode += 1
    rend.close()


if __name__ == "__main__":
    main()
