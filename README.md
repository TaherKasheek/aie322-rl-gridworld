# Coin-Collector Gridworld: RL from scratch

Course project for **AIE322 Advanced Machine Learning** (Alamein International University, Fall 2026).

The project is a small, slippery 2D game. An agent must reach a goal, collect coins on the way, and avoid walls and traps. Three families of reinforcement-learning methods are implemented **from scratch in NumPy** and compared under one shared protocol:

| Family | Method | File |
|---|---|---|
| Dynamic Programming | Value Iteration | [`gridrl/agents/value_iteration.py`](gridrl/agents/value_iteration.py) |
| Temporal Difference | Q-learning (and SARSA) | [`gridrl/agents/td.py`](gridrl/agents/td.py) |
| Policy Gradient | REINFORCE with baseline and entropy bonus | [`gridrl/agents/reinforce.py`](gridrl/agents/reinforce.py) |

The full report is in [`report/AIE322_RL_Gridworld_Report.pdf`](report/AIE322_RL_Gridworld_Report.pdf) (Word version: [`.docx`](report/AIE322_RL_Gridworld_Report.docx)).

![Trained agents playing the same held-out episode](media/final_comparison.gif)

## The game

<img src="figures/fig01_layout.png" width="360" align="right" alt="Game map">

- **8 × 8 grid**: start `S` (top left), goal `G` (bottom right)
- **Coins** (+3, each collected once), **traps** (−10, episode ends), **walls** (block movement)
- **Goal** gives +10 and ends the episode
- Every step costs −0.1; walking into a wall costs an extra −0.5
- **Slippery floor**: with probability 0.1 the agent moves sideways
- Episodes are cut off after 100 steps
- **State** = (row, col, coin bitmask), 512 indices. The bitmask keeps the state Markov.
- **Actions**: Up, Right, Down, Left

The environment has a Gymnasium-style interface (`reset(seed)` and `step(a)`, which returns `(obs, reward, terminated, truncated, info)`). It also exposes its exact transition model, which Dynamic Programming uses.

<br clear="right">

## Results

Each method is evaluated on the same **200 held-out episodes**. Results are mean ± sd over **5 independent training runs** of **3,000 episodes** each. Value Iteration is deterministic.

| Method | Avg. reward | Goal reached | Training time | Env. steps |
|---|---|---|---|---|
| Value Iteration | **12.85** | **97.5%** | **0.005 s** | 0 (uses model) |
| Q-learning | 12.70 ± 0.29 | 97.3% | 1.9 s | 96k |
| SARSA | 12.49 ± 0.62 | 95.3% | 1.7 s | 101k |
| REINFORCE | 2.53 ± 9.85 | 51.3% | 2.3 s | 43k |

- **Value Iteration** finds the optimal policy in 72 sweeps.
- **Q-learning** gets within 1.2% of the optimal return without a model.
- **REINFORCE** learns a working policy in 3 of 5 runs. The other 2 converge to a local optimum that deliberately ends episodes in a trap. More training (10k episodes) doesn't fix them.

<img src="figures/fig05_learning_curves.png" alt="Learning curves">

## Watching the agents learn

`make_videos.py` replays the policy saved at checkpoints during training (episodes 0, 10, 25 … 3000) on the same held-out episode. A live learning curve is drawn next to the grid.

| Q-learning | REINFORCE (successful run) |
|---|---|
| ![](media/training_qlearning.gif) | ![](media/training_reinforce.gif) |

More videos are in [`media/`](media), each as a GIF and an MP4:
- Value Iteration sweeps
- SARSA
- a failed REINFORCE run

## Run it

Requires Python 3.10+.

```bash
pip install -r requirements.txt

python tests/test_env.py        # environment sanity checks (or: python -m pytest -q)
python tune.py                  # hyper-parameter search on separate tuning seeds (~2 min)
python run_experiments.py       # main experiment -> results/ (~1 min)
python ablations.py             # ablation study -> results/ablations.csv (~2 min)
python make_figures.py          # report figures -> figures/
python make_videos.py           # training-progress GIF/MP4 videos -> media/ (needs ffmpeg for MP4)
python report/build_report.py   # rebuild the Word report from the results
```

Live demo in a window:

```bash
python play.py --method qlearning           # vi | qlearning | sarsa | reinforce   (--seed N picks the run)
python play.py --human                      # play it yourself with the arrow keys
```

## Repository layout

```
gridrl/
  config.py              layout, rewards, protocol, hyper-parameters
  env.py                 GridWorld environment + exact model
  evaluation.py          Monte Carlo evaluation, exact policy evaluation
  agents/                value_iteration.py, td.py, reinforce.py
  render.py, draw.py,    Pygame renderer, Matplotlib drawing,
  video.py               GIF/MP4 export
tune.py                  hyper-parameter grid search
run_experiments.py       main experiment
ablations.py             state / reward / slip / budget ablations
make_figures.py          figures/ for the report
make_videos.py           media/ videos
play.py                  live demo / human play
report/                  report (.docx, .pdf) and its build script
results/                 CSV summaries and saved runs (.npz)
tests/                   environment tests
```

## Evaluation protocol

- **Same conditions for every method:** game, reward design, γ = 0.99 and time limit. Q-learning, SARSA and REINFORCE also get the same episode budget.
- **Separate seeds for tuning:** hyper-parameters were chosen on tuning seeds 100–102. The reported runs use seeds 0–4.
- **Held-out evaluation:** evaluation episodes use seeds that are never used in training or tuning. The final policy is evaluated, not a hand-picked checkpoint.
- **Metrics:**
  - average total reward
  - success rate
  - trap rate
  - coins collected
  - episode length
  - training time
  - environment steps
  - the exact discounted value V^π(s₀), computed from the model

See [`CONTRIBUTION_LOG.md`](CONTRIBUTION_LOG.md) for the work log.
