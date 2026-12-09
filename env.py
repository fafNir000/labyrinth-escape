"""
env.py -- Project 02: Labyrinth Escape (Mouse & Traps)
=======================================================

Custom Gymnasium environment written from scratch (pure Python / NumPy).
A mouse starts at ``S`` and must reach the exit cheese ``G`` while avoiding
trap tiles ``T`` (pits / cats) and labyrinth walls ``#``.

Formal MDP (matches the project brief, Section 2)
-------------------------------------------------
* State space  S : grid position (row, col) in {0..H-1} x {0..W-1}.
  The *observation* additionally carries the 4 corridor wall sensors
  (catalog entry #2: "current coordinates + corridor wall sensors").
  Because the sensors are a deterministic function of the position, the
  Markov state used by the tabular learners is ``row * W + col``
  (see :meth:`LabyrinthEscapeEnv.obs_to_state`).
  Optional extension (brief): ``obs_mode="local3x3"`` = partial 3x3 local
  corridor perception.
* Action space A : Discrete(4) -> 0: Up, 1: Down, 2: Left, 3: Right.
* Transitions    : deterministic. Moving into a wall / outside the grid leaves
  the position unchanged (bump). Moving onto a corridor tile advances the agent.
  (Optional ``slip_prob`` makes them stochastic; default 0.0 = brief.)
* Reward R       : +100 reaching the cheese, -100 falling into a trap,
                   -1 per normal step, -2 for bumping into a wall.
  Every non-terminal reward is strictly negative, therefore no reward loop
  can be exploited (looping always lowers the return).
* Termination    : terminated = True on cheese OR on a fatal trap.
                   truncated  = True when the step budget ``max_steps`` (200)
                   is exhausted (the episode never runs longer than max_steps).
  ``trap_mode="reset"`` implements the "(terminal or reset)" variant from the
  brief: -100 and the mouse is sent back to the start, episode continues.

Gymnasium API (v0.26+ / 1.x)
----------------------------
``reset(seed=None, options=None) -> (obs, info)``
``step(action) -> (obs, reward, terminated, truncated, info)``
explicit ``action_space`` / ``observation_space``; ``render_mode`` in
{"human", "ansi", "rgb_array"}.

Run ``python env.py`` for the Milestone-1 self test (Gymnasium env_checker +
random-agent rollouts verifying the reward bounds).
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# --------------------------------------------------------------------------- #
# Constants                                                                   #
# --------------------------------------------------------------------------- #
ACTION_NAMES: Tuple[str, ...] = ("Up", "Down", "Left", "Right")
ACTION_DELTAS: Tuple[Tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))

REWARD_GOAL = 100.0
REWARD_TRAP = -100.0
REWARD_STEP = -1.0
REWARD_BUMP = -2.0

# Tile legend for the ASCII layouts
TILE_FREE, TILE_WALL, TILE_TRAP, TILE_START, TILE_GOAL = ".", "#", "T", "S", "G"
_VALID_TILES = {TILE_FREE, TILE_WALL, TILE_TRAP, TILE_START, TILE_GOAL}

Pos = Tuple[int, int]


def _reference_layout(height: int = 8, width: int = 8) -> List[str]:
    """The exact maze of the reference skeleton in the project brief (Sec. 4)."""
    traps = {(1, 2), (2, 2), (3, 2), (4, 4), (5, 4)}
    walls = {(1, 0), (1, 1), (3, 4), (4, 3)}
    rows = []
    for r in range(height):
        row = []
        for c in range(width):
            if (r, c) == (0, 0):
                row.append(TILE_START)
            elif (r, c) == (height - 1, width - 1):
                row.append(TILE_GOAL)
            elif (r, c) in walls:
                row.append(TILE_WALL)
            elif (r, c) in traps:
                row.append(TILE_TRAP)
            else:
                row.append(TILE_FREE)
        rows.append("".join(row))
    return rows


# --------------------------------------------------------------------------- #
# Maze layouts                                                                #
# --------------------------------------------------------------------------- #
LAYOUTS: Dict[str, List[str]] = {
    # Brief Sec. 4 reference maze (8x8).
    "reference": _reference_layout(),
    # Layout A (8x8, training maze of Experiment 3 and main benchmark).
    # Two equally short (16-step) routes through the lower half, both lined
    # by traps; the top shortcut through (1,4) is blocked by a trap.
    "A": [
        "S.....#.",
        "###.T.#.",
        "...#....",
        ".#.#.#T.",
        ".#...#..",
        ".#T#.#.#",
        "...#....",
        "##...T.G",
    ],
    # Layout B (8x8, test maze of Experiment 3): SAME walls as A, traps shifted:
    #   (1,4)->(2,4)  lands on A's left optimal route,
    #   (3,6)->(4,7)  lands on A's right optimal route,
    #   (5,2)->(6,2)  shifted one row down.
    # Removing the trap at (1,4) opens a new 14-step shortcut that the
    # A-trained agent has never valued.
    "B": [
        "S.....#.",
        "###...#.",
        "...#T...",
        ".#.#.#..",
        ".#...#.T",
        ".#.#.#.#",
        "..T#....",
        "##...T.G",
    ],
    # Experiment 1: cliff-style trap routing (4x10).
    # Row 2 = shortest corridor (11 steps) running right next to a line of
    # traps (row 3).  Row 0 = longer (15 steps) but safe corridor, separated
    # from the risky one by a wall.
    "cliff": [
        "..........",
        ".########.",
        "..........",
        "STTTTTTTTG",
    ],
}


def parse_layout(layout: Union[str, Sequence[str]]) -> List[str]:
    """Return the layout rows for a registered name or a custom list of strings."""
    if isinstance(layout, str):
        if layout not in LAYOUTS:
            raise ValueError(f"Unknown layout '{layout}'. Available: {sorted(LAYOUTS)}")
        rows = list(LAYOUTS[layout])
    else:
        rows = [str(r) for r in layout]
    if len(rows) == 0 or len(rows[0]) == 0:
        raise ValueError("Layout must be a non-empty list of equal-length strings.")
    width = len(rows[0])
    for r, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"Layout row {r} has length {len(row)}, expected {width}.")
        bad = set(row) - _VALID_TILES
        if bad:
            raise ValueError(f"Layout row {r} contains invalid tiles {bad}. Legend: . # T S G")
    flat = "".join(rows)
    if flat.count(TILE_START) != 1 or flat.count(TILE_GOAL) != 1:
        raise ValueError("Layout must contain exactly one 'S' (start) and one 'G' (cheese).")
    return rows


class LabyrinthEscapeEnv(gym.Env):
    """Mouse-in-a-labyrinth environment with walls, traps and an exit cheese.

    Parameters
    ----------
    layout : str or list[str]
        Name in :data:`LAYOUTS` ("A", "B", "cliff", "reference") or a custom
        ASCII grid using the legend ``. # T S G``.
    max_steps : int
        Step budget; ``truncated=True`` when it is exhausted (brief: 200).
    obs_mode : {"sensors", "position", "local3x3"}
        * "position" -> [row, col]                                   (skeleton)
        * "sensors"  -> [row, col, wall_up, wall_down, wall_left, wall_right]
                        (+4 trap sensors if ``sense_traps``)         (default)
        * "local3x3" -> [row, col] + 9 codes of the 3x3 neighbourhood
                        (0 corridor, 1 wall/outside, 2 trap if visible, 3 cheese)
    sense_traps : bool
        False = hidden traps (default, the mouse cannot perceive them),
        True  = visible traps (adjacent traps appear in the observation).
    trap_mode : {"terminal", "reset"}
        "terminal": trap ends the episode (default). "reset": -100 and the mouse
        restarts at S, the episode continues.
    slip_prob : float
        Probability that the executed action is replaced by a uniformly random
        one (0.0 = deterministic dynamics of the brief).
    reward_goal, reward_trap, reward_step, reward_bump : float
        Reward constants (defaults = brief: +100, -100, -1, -2).
    render_mode : {None, "human", "ansi", "rgb_array"}
    """

    metadata = {"render_modes": ["human", "ansi", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        layout: Union[str, Sequence[str]] = "A",
        max_steps: int = 200,
        obs_mode: str = "sensors",
        sense_traps: bool = False,
        trap_mode: str = "terminal",
        slip_prob: float = 0.0,
        reward_goal: float = REWARD_GOAL,
        reward_trap: float = REWARD_TRAP,
        reward_step: float = REWARD_STEP,
        reward_bump: float = REWARD_BUMP,
        render_mode: Optional[str] = None,
    ):
        super().__init__()

        # ---------------- argument validation ----------------
        if obs_mode not in ("sensors", "position", "local3x3"):
            raise ValueError("obs_mode must be 'sensors', 'position' or 'local3x3'.")
        if trap_mode not in ("terminal", "reset"):
            raise ValueError("trap_mode must be 'terminal' or 'reset'.")
        if not 0.0 <= float(slip_prob) <= 1.0:
            raise ValueError("slip_prob must be in [0, 1].")
        if int(max_steps) <= 0:
            raise ValueError("max_steps must be a positive integer.")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']} or None.")

        self.layout_name = layout if isinstance(layout, str) else "custom"
        self.grid: List[str] = parse_layout(layout)
        self.H, self.W = len(self.grid), len(self.grid[0])
        self.max_steps = int(max_steps)
        self.obs_mode = obs_mode
        self.sense_traps = bool(sense_traps)
        self.trap_mode = trap_mode
        self.slip_prob = float(slip_prob)
        self.reward_goal = float(reward_goal)
        self.reward_trap = float(reward_trap)
        self.reward_step = float(reward_step)
        self.reward_bump = float(reward_bump)
        self.render_mode = render_mode

        # ---------------- static maze description ----------------
        self.walls = set()
        self.traps = set()
        for r, row in enumerate(self.grid):
            for c, ch in enumerate(row):
                if ch == TILE_WALL:
                    self.walls.add((r, c))
                elif ch == TILE_TRAP:
                    self.traps.add((r, c))
                elif ch == TILE_START:
                    self.start: Pos = (r, c)
                elif ch == TILE_GOAL:
                    self.goal: Pos = (r, c)

        self.wall_grid = np.zeros((self.H, self.W), dtype=bool)
        self.trap_grid = np.zeros((self.H, self.W), dtype=bool)
        for p in self.walls:
            self.wall_grid[p] = True
        for p in self.traps:
            self.trap_grid[p] = True

        # Layout sanity: the cheese must be reachable without stepping on traps.
        self.shortest_path: List[Pos] = self._bfs_shortest_path()
        if not self.shortest_path:
            raise ValueError("Invalid layout: the cheese is unreachable without crossing a trap.")

        # ---------------- spaces ----------------
        self.action_space = spaces.Discrete(4)  # 0 Up, 1 Down, 2 Left, 3 Right
        low = [0, 0]
        high = [self.H - 1, self.W - 1]
        if obs_mode == "sensors":
            n_sensors = 8 if self.sense_traps else 4
            low += [0] * n_sensors
            high += [1] * n_sensors
        elif obs_mode == "local3x3":
            low += [0] * 9
            high += [3] * 9
        self.observation_space = spaces.Box(
            low=np.array(low, dtype=np.int32),
            high=np.array(high, dtype=np.int32),
            dtype=np.int32,
        )

        # ---------------- dynamic state ----------------
        self._agent_pos: Optional[Pos] = None
        self._steps = 0
        self._trap_hits = 0
        self._last_event = "reset"

    # ------------------------------------------------------------------ #
    # Helpers                                                            #
    # ------------------------------------------------------------------ #
    @property
    def n_states(self) -> int:
        """Number of tabular states (one per grid cell)."""
        return self.H * self.W

    @property
    def agent_pos(self) -> Optional[Pos]:
        return self._agent_pos

    def in_bounds(self, pos: Pos) -> bool:
        return 0 <= pos[0] < self.H and 0 <= pos[1] < self.W

    def is_blocked(self, pos: Pos) -> bool:
        """True for walls and for cells outside the grid."""
        return (not self.in_bounds(pos)) or pos in self.walls

    def is_terminal_pos(self, pos: Pos) -> bool:
        return pos == self.goal or (pos in self.traps and self.trap_mode == "terminal")

    def pos_to_state(self, pos: Pos) -> int:
        return int(pos[0]) * self.W + int(pos[1])

    def state_to_pos(self, state: int) -> Pos:
        return int(state) // self.W, int(state) % self.W

    def obs_to_state(self, obs: np.ndarray) -> int:
        """Tabular state index from an observation (first two entries = row, col)."""
        return int(obs[0]) * self.W + int(obs[1])

    def free_cells(self) -> List[Pos]:
        """All non-wall cells (corridor, start, goal and trap tiles)."""
        return [(r, c) for r in range(self.H) for c in range(self.W) if (r, c) not in self.walls]

    def trap_adjacent(self, pos: Pos) -> bool:
        """True if a trap is one move away from ``pos`` (cliff-edge cell)."""
        return any((pos[0] + dr, pos[1] + dc) in self.traps for dr, dc in ACTION_DELTAS)

    def _bfs_shortest_path(self) -> List[Pos]:
        prev: Dict[Pos, Optional[Pos]] = {self.start: None}
        queue = deque([self.start])
        while queue:
            p = queue.popleft()
            if p == self.goal:
                break
            for dr, dc in ACTION_DELTAS:
                n = (p[0] + dr, p[1] + dc)
                if not self.is_blocked(n) and n not in self.traps and n not in prev:
                    prev[n] = p
                    queue.append(n)
        if self.goal not in prev:
            return []
        path, p = [], self.goal
        while p is not None:
            path.append(p)
            p = prev[p]
        return path[::-1]

    # ------------------------------------------------------------------ #
    # Model (single source of truth for the dynamics)                    #
    # ------------------------------------------------------------------ #
    def model_step(self, pos: Pos, action: int) -> Tuple[Pos, float, bool, str]:
        """Deterministic transition model ``(pos, action) -> (next_pos, r, terminated, event)``.

        Used by :meth:`step` and by planning code (e.g. value iteration in
        train.py).  It never mutates the environment.
        """
        dr, dc = ACTION_DELTAS[int(action)]
        nxt = (pos[0] + dr, pos[1] + dc)
        if self.is_blocked(nxt):
            return pos, self.reward_bump, False, "bump"
        if nxt in self.traps:
            if self.trap_mode == "terminal":
                return nxt, self.reward_trap, True, "trap"
            return self.start, self.reward_trap, False, "trap_reset"
        if nxt == self.goal:
            return nxt, self.reward_goal, True, "goal"
        return nxt, self.reward_step, False, "move"

    def action_probs(self, action: int) -> np.ndarray:
        """Distribution of the *executed* action given the chosen one (slip model)."""
        p = np.full(4, self.slip_prob / 4.0)
        p[int(action)] += 1.0 - self.slip_prob
        return p

    # ------------------------------------------------------------------ #
    # Observation                                                        #
    # ------------------------------------------------------------------ #
    def _cell_code(self, pos: Pos) -> int:
        if self.is_blocked(pos):
            return 1
        if pos in self.traps:
            return 2 if self.sense_traps else 0
        if pos == self.goal:
            return 3
        return 0

    def _get_obs(self) -> np.ndarray:
        r, c = self._agent_pos
        obs = [r, c]
        if self.obs_mode == "sensors":
            obs += [int(self.is_blocked((r + dr, c + dc))) for dr, dc in ACTION_DELTAS]
            if self.sense_traps:
                obs += [int((r + dr, c + dc) in self.traps) for dr, dc in ACTION_DELTAS]
        elif self.obs_mode == "local3x3":
            obs += [self._cell_code((r + dr, c + dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
        return np.array(obs, dtype=np.int32)

    def _get_info(self) -> Dict[str, Any]:
        return {
            "pos": (int(self._agent_pos[0]), int(self._agent_pos[1])),
            "steps": int(self._steps),
            "event": self._last_event,
            "trap_hits": int(self._trap_hits),
            "is_success": self._last_event == "goal",
        }

    # ------------------------------------------------------------------ #
    # Gymnasium API                                                      #
    # ------------------------------------------------------------------ #
    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)  # seeds self.np_random
        start = self.start
        if options is not None and "start_pos" in options:
            start = (int(options["start_pos"][0]), int(options["start_pos"][1]))
            if self.is_blocked(start) or start in self.traps or start == self.goal:
                raise ValueError(f"options['start_pos']={start} must be a free, non-terminal cell.")
        self._agent_pos = start
        self._steps = 0
        self._trap_hits = 0
        self._last_event = "reset"
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), self._get_info()

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self._agent_pos is None:
            raise RuntimeError("Call reset() before step().")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}; expected an int in [0, 3].")
        action = int(action)

        executed = action
        if self.slip_prob > 0.0 and self.np_random.random() < self.slip_prob:
            executed = int(self.np_random.integers(0, 4))

        next_pos, reward, terminated, event = self.model_step(self._agent_pos, executed)
        self._agent_pos = next_pos
        self._steps += 1
        self._last_event = event
        if event in ("trap", "trap_reset"):
            self._trap_hits += 1

        # Time limit: never more than max_steps steps per episode.
        truncated = (not terminated) and self._steps >= self.max_steps

        info = self._get_info()
        info["action"] = action
        info["executed_action"] = executed
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------ #
    # Rendering                                                          #
    # ------------------------------------------------------------------ #
    def _ansi(self) -> str:
        rows = []
        for r in range(self.H):
            chars = []
            for c in range(self.W):
                if self._agent_pos is not None and (r, c) == self._agent_pos:
                    chars.append("M")  # the mouse
                else:
                    chars.append(self.grid[r][c])
            rows.append(" ".join(chars))
        header = f"step={self._steps} event={self._last_event}"
        return header + "\n" + "\n".join(rows) + "\n"

    def _rgb(self, cell: int = 32) -> np.ndarray:
        colors = {
            TILE_FREE: (235, 235, 235),
            TILE_START: (170, 210, 255),
            TILE_WALL: (40, 40, 40),
            TILE_TRAP: (220, 60, 60),
            TILE_GOAL: (250, 200, 40),
        }
        img = np.zeros((self.H * cell, self.W * cell, 3), dtype=np.uint8)
        for r in range(self.H):
            for c in range(self.W):
                img[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = colors[self.grid[r][c]]
                # thin grid lines
                img[r * cell, c * cell:(c + 1) * cell] = (180, 180, 180)
                img[r * cell:(r + 1) * cell, c * cell] = (180, 180, 180)
        if self._agent_pos is not None:
            r, c = self._agent_pos
            q = cell // 4
            img[r * cell + q:(r + 1) * cell - q, c * cell + q:(c + 1) * cell - q] = (120, 120, 140)
        return img

    def render(self):
        if self.render_mode is None:
            gym.logger.warn("render() called without render_mode; pass render_mode at construction.")
            return None
        if self.render_mode == "ansi":
            return self._ansi()
        if self.render_mode == "rgb_array":
            return self._rgb()
        print(self._ansi())  # "human"
        return None

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# Registration (gym.make("LabyrinthEscape-v0", layout="A"))                   #
# --------------------------------------------------------------------------- #
ENV_ID = "LabyrinthEscape-v0"
if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point=LabyrinthEscapeEnv)


# --------------------------------------------------------------------------- #
# Milestone 1 self-test: API conformance + random agent reward bounds         #
# --------------------------------------------------------------------------- #
def _self_test(n_episodes: int = 200, seed: int = 0) -> None:
    from gymnasium.utils.env_checker import check_env

    for name in LAYOUTS:
        for obs_mode in ("sensors", "position", "local3x3"):
            for sense in (False, True):
                check_env(LabyrinthEscapeEnv(layout=name, obs_mode=obs_mode, sense_traps=sense), skip_render_check=True)
        check_env(LabyrinthEscapeEnv(layout=name, trap_mode="reset", slip_prob=0.1), skip_render_check=True)
        # render modes are checked explicitly below
        check_env(LabyrinthEscapeEnv(layout=name, render_mode="rgb_array"), skip_render_check=True)
        env = LabyrinthEscapeEnv(layout=name, render_mode="rgb_array")
        env.reset(seed=seed)
        img = env.render()
        assert isinstance(img, np.ndarray) and img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3
        env = LabyrinthEscapeEnv(layout=name, render_mode="ansi")
        env.reset(seed=seed)
        assert isinstance(env.render(), str)
    print("[ok] gymnasium.utils.env_checker.check_env passed for all layouts / modes; render modes ok")

    rng = np.random.default_rng(seed)
    for name in LAYOUTS:
        env = LabyrinthEscapeEnv(layout=name)
        env.action_space.seed(seed)
        rewards_seen, returns, outcomes = set(), [], {"goal": 0, "trap": 0, "truncated": 0}
        for ep in range(n_episodes):
            obs, info = env.reset(seed=int(rng.integers(1 << 31)) if ep == 0 else None)
            assert env.observation_space.contains(obs)
            total, done = 0.0, False
            while not done:
                obs, r, term, trunc, info = env.step(env.action_space.sample())
                assert env.observation_space.contains(obs)
                assert info["steps"] <= env.max_steps
                rewards_seen.add(r)
                total += r
                done = term or trunc
            outcomes["truncated" if trunc else info["event"]] += 1
            returns.append(total)
        assert rewards_seen <= {REWARD_GOAL, REWARD_TRAP, REWARD_STEP, REWARD_BUMP}, rewards_seen
        lo = env.reward_trap + env.reward_bump * (env.max_steps - 1)
        hi = env.reward_goal
        assert all(lo <= g <= hi for g in returns)
        print(
            f"[ok] layout={name:9s} {env.H}x{env.W}  shortest path={len(env.shortest_path) - 1:2d} steps"
            f" | random agent: mean return {np.mean(returns):8.2f}, min {min(returns):7.1f},"
            f" max {max(returns):6.1f}, outcomes {outcomes}"
        )

    env = gym.make(ENV_ID, layout="cliff", render_mode="ansi")
    env.reset(seed=seed)
    print(env.render())
    env.close()


if __name__ == "__main__":
    _self_test()
