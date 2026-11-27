"""
Coin-Collector Gridworld: the game environment.

The agent walks on a 2D grid from the start cell (S) to the goal (G). On the
way it can pick up coins (C) for a bonus, it must not walk into traps (T), and
it cannot pass through walls (#). The floor is slippery, so with probability
``slip_prob`` the agent moves to one side of the direction it chose.

RL formulation (see the report, Section 2, for the full specification)
-----------------------------------------------------------------------
* State  s = (row, col, coin_mask). ``coin_mask`` is a bitmask of the coins
  already collected, which makes the state Markov: the reward for stepping on
  a coin cell depends on whether that coin is still there.
  Encoded as a single integer  s = (row * W + col) * 2**K + coin_mask.
* Actions a in {0: Up, 1: Right, 2: Down, 3: Left}.
* Transitions: the intended move with probability 1 - slip_prob, each of the
  two perpendicular moves with probability slip_prob / 2. Moving into a wall
  or the border leaves the agent where it is.
* Rewards: step cost, bump penalty, coin bonus, goal bonus, trap penalty
  (values in config.REWARDS). The rewards of one transition are summed.
* Termination: entering the goal or a trap ends the episode (terminated).
  After ``max_steps`` actions the episode is cut off (truncated).

Interface (Gymnasium-style)
---------------------------
    obs = env.reset(seed)
    obs, reward, terminated, truncated, info = env.step(action)

For Dynamic Programming the environment also exposes its exact model as
arrays ``next_state``, ``prob``, ``reward`` and ``done`` of shape
(n_states, n_actions, 3). The model and ``step`` use the same function
(``_outcome``), so they can never disagree.
"""

from __future__ import annotations

import numpy as np

from . import config as C

ACTION_NAMES = ("Up", "Right", "Down", "Left")
# (d_row, d_col) for each action; row 0 is the top of the grid
DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))


class GridWorld:
    """Slippery gridworld with walls, traps, coins and a goal."""

    n_actions = 4

    def __init__(
        self,
        layout=C.LAYOUT,
        slip_prob: float = C.SLIP_PROB,
        rewards: dict | None = None,
        max_steps: int = C.MAX_STEPS,
        obs_mode: str = "full",
        seed: int | None = None,
    ):
        # ---- parse the layout ------------------------------------------
        self.layout = tuple(layout)
        self.height = len(self.layout)
        self.width = len(self.layout[0])
        self.walls, self.traps, self.coins = set(), set(), []
        self.start = self.goal = None
        for r, row in enumerate(self.layout):
            assert len(row) == self.width, "layout rows must have equal length"
            for c, ch in enumerate(row):
                if ch == "#":
                    self.walls.add((r, c))
                elif ch == "T":
                    self.traps.add((r, c))
                elif ch == "C":
                    self.coins.append((r, c))
                elif ch == "S":
                    self.start = (r, c)
                elif ch == "G":
                    self.goal = (r, c)
        assert self.start is not None and self.goal is not None
        self.coin_bit = {pos: 1 << k for k, pos in enumerate(self.coins)}
        self.n_coins = len(self.coins)
        self.n_masks = 2 ** self.n_coins
        self.n_states = self.height * self.width * self.n_masks

        # ---- dynamics / reward settings --------------------------------
        self.slip_prob = float(slip_prob)
        self.rewards = dict(C.REWARDS if rewards is None else rewards)
        self.max_steps = int(max_steps)

        # ---- what the agent observes -----------------------------------
        # "full":     the whole state (position + coin mask)   -> Markov
        # "position": only the cell, coins are hidden          -> NOT Markov
        #             (used only in the state-representation ablation)
        assert obs_mode in ("full", "position")
        self.obs_mode = obs_mode
        self.n_obs = self.n_states if obs_mode == "full" else self.height * self.width
        self.obs_of_state = np.array([self.observe(s) for s in range(self.n_states)])

        self.rng = np.random.default_rng(seed)
        self.state = None
        self.steps = 0
        self._build_model()

    # ------------------------------------------------------------------
    # State encoding helpers
    # ------------------------------------------------------------------
    def encode(self, row: int, col: int, mask: int) -> int:
        return (row * self.width + col) * self.n_masks + mask

    def decode(self, s: int) -> tuple[int, int, int]:
        cell, mask = divmod(int(s), self.n_masks)
        row, col = divmod(cell, self.width)
        return row, col, mask

    def observe(self, s: int) -> int:
        """Map a full state to what the agent sees."""
        return int(s) if self.obs_mode == "full" else int(s) // self.n_masks

    def is_terminal(self, s: int) -> bool:
        r, c, _ = self.decode(s)
        return (r, c) in self.traps or (r, c) == self.goal

    def is_valid(self, s: int) -> bool:
        """False for states that can never occur (agent inside a wall)."""
        r, c, _ = self.decode(s)
        return (r, c) not in self.walls

    @property
    def start_state(self) -> int:
        return self.encode(*self.start, 0)

    # ------------------------------------------------------------------
    # Core transition logic (shared by step() and the DP model)
    # ------------------------------------------------------------------
    def _slip_directions(self, action: int) -> tuple[int, int, int]:
        """Intended direction, then the two perpendicular ones."""
        return action, (action + 1) % 4, (action + 3) % 4

    def _slip_probs(self) -> tuple[float, float, float]:
        p = self.slip_prob
        return 1.0 - p, p / 2.0, p / 2.0

    def _outcome(self, s: int, direction: int):
        """Deterministic result of actually moving in ``direction`` from s.

        Returns (next_state, reward, terminated, event) where event is one of
        None, "coin", "goal", "trap" (used for logging and statistics).
        """
        r, c, mask = self.decode(s)
        dr, dc = DELTAS[direction]
        nr, nc = r + dr, c + dc
        reward = self.rewards["step"]
        event = None
        # walls and the border block the move
        if not (0 <= nr < self.height and 0 <= nc < self.width) or (nr, nc) in self.walls:
            nr, nc = r, c
            reward += self.rewards["bump"]
            event = "bump"
        # collect a coin the first time the cell is entered
        bit = self.coin_bit.get((nr, nc), 0)
        if bit and not (mask & bit):
            mask |= bit
            reward += self.rewards["coin"]
            event = "coin"
        terminated = False
        if (nr, nc) == self.goal:
            reward += self.rewards["goal"]
            terminated, event = True, "goal"
        elif (nr, nc) in self.traps:
            reward += self.rewards["trap"]
            terminated, event = True, "trap"
        return self.encode(nr, nc, mask), reward, terminated, event

    # ------------------------------------------------------------------
    # Exact model for Dynamic Programming
    # ------------------------------------------------------------------
    def _build_model(self) -> None:
        """Tabulate p(s', r | s, a) as arrays of shape (S, A, 3).

        Terminal and invalid states are absorbing with zero reward, so their
        value is 0 under any policy.
        """
        S, A = self.n_states, self.n_actions
        self.next_state = np.zeros((S, A, 3), dtype=np.int64)
        self.prob = np.zeros((S, A, 3))
        self.reward = np.zeros((S, A, 3))
        self.done = np.ones((S, A, 3), dtype=bool)
        probs = self._slip_probs()
        for s in range(S):
            if self.is_terminal(s) or not self.is_valid(s):
                self.next_state[s] = s
                self.prob[s, :, 0] = 1.0
                continue
            for a in range(A):
                for k, d in enumerate(self._slip_directions(a)):
                    s2, rew, term, _ = self._outcome(s, d)
                    self.next_state[s, a, k] = s2
                    self.prob[s, a, k] = probs[k]
                    self.reward[s, a, k] = rew
                    self.done[s, a, k] = term

    # ------------------------------------------------------------------
    # Gymnasium-style interface
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> int:
        """Start a new episode and return the first observation."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.start_state
        self.steps = 0
        return self.observe(self.state)

    def step(self, action: int):
        """Apply ``action``; return (obs, reward, terminated, truncated, info)."""
        assert self.state is not None, "call reset() first"
        # sample the actual direction (slippery floor)
        u = self.rng.random()
        p_main, p_side, _ = self._slip_probs()
        k = 0 if u < p_main else (1 if u < p_main + p_side else 2)
        direction = self._slip_directions(int(action))[k]

        s2, reward, terminated, event = self._outcome(self.state, direction)
        self.state = s2
        self.steps += 1
        truncated = (not terminated) and self.steps >= self.max_steps
        info = {
            "event": event,
            "slipped": k != 0,
            "coins": bin(self.decode(s2)[2]).count("1"),
            "state": s2,
        }
        return self.observe(s2), reward, terminated, truncated, info

    # ------------------------------------------------------------------
    def policy_over_states(self, pi_obs: np.ndarray) -> np.ndarray:
        """Expand a policy defined on observations to all full states."""
        return pi_obs[self.obs_of_state]
