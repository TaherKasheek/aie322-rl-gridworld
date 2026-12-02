"""
Central configuration for the whole project.

Every experiment script imports its settings from here, so the game, the
reward design and the training budget are identical for all methods unless a
script explicitly overrides them (e.g. the ablation study).
"""

# --------------------------------------------------------------------------
# Game layout
# --------------------------------------------------------------------------
# S = start, G = goal, # = wall, T = trap (pit), C = coin (collectible), . = floor
LAYOUT = (
    "S..#...C",
    ".#.#.T..",
    ".#...#..",
    ".C#T.#.T",
    "...#....",
    "T#...##.",
    "..C.T...",
    ".#....TG",
)

# --------------------------------------------------------------------------
# Dynamics and rewards
# --------------------------------------------------------------------------
SLIP_PROB = 0.1     # total probability that the agent slips sideways (split 50/50)
MAX_STEPS = 100     # time limit: the episode is truncated after this many steps
GAMMA = 0.99        # discount factor, shared by all methods

REWARDS = {
    "step": -0.1,   # every action costs a little -> encourages short paths
    "bump": -0.5,   # extra penalty for walking into a wall or the border
    "coin": 3.0,    # collecting a coin (each coin can be collected once)
    "goal": 10.0,   # reaching the goal (terminal)
    "trap": -10.0,  # falling into a trap (terminal)
}

# --------------------------------------------------------------------------
# Experimental protocol
# --------------------------------------------------------------------------
TRAIN_EPISODES = 3000                 # same episode budget for every sample-based method
TRAIN_SEEDS = list(range(20))        # 20 independent training runs reported in the results
TUNING_SEEDS = [100, 101, 102]        # used ONLY for hyper-parameter selection
EVAL_EPISODES = 200                   # evaluation episodes per trained agent
EVAL_SEED_OFFSET = 1_000_000          # eval episodes use seeds never seen in training/tuning
CURVE_EVERY = 50                      # episodes between exact evaluations of the current policy

# --------------------------------------------------------------------------
# Hyper-parameters (final values; chosen with tune.py on TUNING_SEEDS)
# --------------------------------------------------------------------------
VALUE_ITERATION = {"theta": 1e-8, "max_sweeps": 10_000}

QLEARNING = {"alpha": 0.2, "eps_start": 1.0, "eps_end": 0.05, "eps_decay_frac": 0.6}
SARSA = {"alpha": 0.05, "eps_start": 1.0, "eps_end": 0.05, "eps_decay_frac": 0.6}
REINFORCE = {"alpha_theta": 0.05, "alpha_w": 0.2, "entropy_beta": 0.02}
ACTOR_CRITIC = {"alpha_theta": 0.3, "alpha_w": 0.03, "entropy_beta": 0.0}
