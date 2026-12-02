# Contribution Log

**Project:** Coin-Collector Gridworld (AIE322 Advanced Machine Learning, Fall 2026)
**Team:** individual project. All tasks below were done by the single team member.
**Member:** Taher Awad, student ID 21100797

Each task lists its evidence: the files it produced and the git commit that added them. Run `git show <commit>` to see the exact changes.

| # | Task | Requirement | Evidence (files) | Commit |
|---|---|---|---|---|
| 1 | Chose the Gridworld game. Designed the 8×8 layout with walls, traps, coins and goal. Wrote the MDP specification (states with coin bitmask, actions, slip dynamics, rewards, termination). | 1.1–1.3 | `gridrl/config.py`, `gridrl/env.py` | `f5a2458` |
| 2 | Implemented the environment: Gymnasium-style `reset`/`step`, plus an exact transition model built from the same function. Wrote environment tests (model probabilities, reachability, step matches model, coin/bump/truncation). | 2.1 | `gridrl/env.py`, `tests/test_env.py` | `f5a2458` |
| 3 | Implemented Value Iteration (Dynamic Programming). | 2.2a | `gridrl/agents/value_iteration.py` | `e381750` |
| 4 | Implemented Q-learning and SARSA (Temporal Difference). | 2.2b | `gridrl/agents/td.py` | `e381750` |
| 5 | Implemented REINFORCE with a learned baseline (Policy Gradient). Diagnosed the policy collapse and added an entropy bonus. | 2.2c | `gridrl/agents/reinforce.py` | `e381750` |
| 6 | Wrote the evaluation code: Monte Carlo evaluation, and exact policy evaluation for noise-free learning curves. | 3.1–3.2 | `gridrl/evaluation.py` | `e381750` |
| 7 | Ran the hyper-parameter search on separate tuning seeds. | 2.3, 3.5 | `tune.py`, `results/tuning.csv` | `a700f19` |
| 8 | Ran the main experiment: 5 runs × 3,000 episodes per method, 200 held-out evaluation episodes. | 3.1–3.3 | `run_experiments.py`, `results/summary.csv`, `results/eval_runs.csv`, `results/runs/` | `a700f19` |
| 9 | Ran the ablation study: state representation, reward design, slip probability, training budget. | 3.5 | `ablations.py`, `results/ablations.csv` | `a700f19` |
| 10 | Made the design illustrations: map, transition diagram, flowchart. | 1.4 | `make_figures.py`, `figures/fig01–fig03` | `82f7caa` |
| 11 | Made the result figures: convergence, comparison, policies, sensitivity, ablations. | 3.2, 3.4 | `make_figures.py`, `gridrl/draw.py`, `figures/fig04–fig12` | `82f7caa` |
| 12 | Built the Pygame visualisation, live demo and human-play mode. | 2.5 | `gridrl/render.py`, `play.py` | `ea24086` |
| 13 | Recorded training-progress and final-comparison videos (GIF + MP4). | 2.5 | `make_videos.py`, `gridrl/video.py`, `media/` | `ea24086` |
| 14 | Wrote the report (all 7 required sections) and its build script. | 4 | `report/build_report.py`, `report/AIE322_RL_Gridworld_Report.docx`, `.pdf` | `03153c1` |
| 15 | Wrote the README, run instructions and this contribution log. | 5.2, deliverables | `README.md`, `CONTRIBUTION_LOG.md` | `30bafec` |
| 16 | Implemented a one-step Actor-Critic as a second Policy Gradient method. It fixes REINFORCE's trap local optimum by using the critic's TD error as the advantage. | 2.2c | `gridrl/agents/actor_critic.py` | `cc7d3c7` |
| 17 | Raised the experiment to 20 runs per method. Added 95% confidence intervals and Welch's t-tests with Holm correction. Tuned the Actor-Critic on the tuning seeds. | 3.3–3.4 | `gridrl/stats.py`, `run_experiments.py`, `tune.py`, `results/significance.csv` | `619467e` |
| 18 | Updated figures and videos for five methods with confidence bands. Added a per-run comparison of REINFORCE and Actor-Critic. | 2.5, 3.4 | `make_figures.py`, `make_videos.py`, `figures/`, `media/` | `8aa3d4a` |
| 19 | Re-ran the ablations with 20 runs and the Actor-Critic. Updated the report, README and this log. | 3.5, 4 | `ablations.py`, `results/ablations.csv`, `report/`, `README.md` | `e15562e`, `4c1e5a2`, `441ea8f` |
| 20 | Made the 21-slide presentation with speaker notes for the oral discussion. | 5.3, presentation | `presentation/AIE322_RL_Gridworld_Slides.pdf`, `presentation/SPEAKER_NOTES.md` | see `git log` |

## Timeline

| Date | Work |
|---|---|
| 2026-11-27 | Environment design and implementation, tests |
| 2026-11-27 | Value Iteration, Q-learning, SARSA, REINFORCE; diagnosed REINFORCE collapse |
| 2026-11-27 | Tuning, main experiment, ablations |
| 2026-11-27 | Figures, Pygame demo, training videos |
| 2026-11-27 | Report, README, contribution log |
| 2026-12-02 | Actor-Critic, 20-run experiments with significance tests, updated figures, videos, ablations and report |
| 2026-12-02 | Presentation slides and speaker notes |
