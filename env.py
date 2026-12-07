"""
Custom Gymnasium environment for Project 02: Labyrinth Escape (Mouse & Traps).

State: (row, col)
Actions: 0=Up, 1=Down, 2=Left, 3=Right
Rewards:
    +100: reach the cheese / exit
    -100: enter a fatal trap
    -1: ordinary step
    -2: attempt to move into a wall or outside the maze

The environment is intentionally implemented from scratch using NumPy and
Gymnasium. It does not use a pre-packaged Gymnasium environment.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Set, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


Position = Tuple[int, int]

# Two layouts are provided for the required generalization experiment.
# Layout A retains the wall/trap coordinates shown in the project brief.
LAYOUTS: Dict[str, Dict[str, Set[Position]]] = {
    "A": {
        "walls": {
            (1, 0), (1, 1), (3, 4), (4, 3),
        },
        "traps": {
            (1, 2), (2, 2), (3, 2), (4, 4), (5, 4),
        },
    },
    "B": {
        # Same maze dimensions, but the hazard locations are shifted.
        "walls": {
            (1, 0), (1, 1), (3, 4), (4, 3),
        },
        "traps": {
            (1, 3), (2, 3), (3, 3), (4, 5), (5, 5),
        },
    },
}


class LabyrinthEscapeEnv(gym.Env):
    """
    A mouse navigates a grid labyrinth to reach cheese while avoiding traps.

    Parameters
    ----------
    height, width:
        Number of rows and columns. The supplied layouts are designed for 8x8.
    layout:
        "A" or "B", or a custom mapping with "walls" and "traps" sets.
    max_steps:
        Maximum number of actions in one episode. Exceeding this limit
        truncates the episode.
    render_mode:
        None or "ansi". ANSI rendering returns a printable maze string.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    ACTIONS = {
        0: (-1, 0),  # Up
        1: (1, 0),   # Down
        2: (0, -1),  # Left
        3: (0, 1),   # Right
    }

    ACTION_NAMES = {
        0: "Up",
        1: "Down",
        2: "Left",
        3: "Right",
    }

    def __init__(
        self,
        height: int = 8,
        width: int = 8,
        layout: str = "A",
        max_steps: int = 200,
        render_mode: Optional[str] = None,
        walls: Optional[Iterable[Position]] = None,
        traps: Optional[Iterable[Position]] = None,
    ):
        super().__init__()

        if height < 2 or width < 2:
            raise ValueError("height and width must both be at least 2.")
        if max_steps <= 0:
            raise ValueError("max_steps must be a positive integer.")
        if render_mode not in (None, "ansi"):
            raise ValueError("render_mode must be None or 'ansi'.")

        self.height = int(height)
        self.width = int(width)
        self.H = self.height  # aliases matching the project starter skeleton
        self.W = self.width
        self.max_steps = int(max_steps)
        self.render_mode = render_mode

        self.start: Position = (0, 0)
        self.goal: Position = (self.height - 1, self.width - 1)

        if walls is None and traps is None:
            if layout not in LAYOUTS:
                raise ValueError(f"Unknown layout {layout!r}; choose 'A' or 'B'.")
            selected = LAYOUTS[layout]
            self.walls = set(selected["walls"])
            self.traps = set(selected["traps"])
            self.layout_name = layout
        else:
            self.walls = set(walls or ())
            self.traps = set(traps or ())
            self.layout_name = "custom"

        self._validate_layout()

        # The observation is the mouse's (row, column) coordinate.
        self.observation_space = spaces.Box(
            low=np.array([0, 0], dtype=np.int32),
            high=np.array([self.height - 1, self.width - 1], dtype=np.int32),
            dtype=np.int32,
        )
        self.action_space = spaces.Discrete(4)

        self.agent_pos: Position = self.start
        self.steps = 0
        self._episode_over = False

    def _validate_layout(self) -> None:
        """Check that all special cells are valid and do not overlap."""
        for name, cells in (("wall", self.walls), ("trap", self.traps)):
            for cell in cells:
                r, c = cell
                if not (0 <= r < self.height and 0 <= c < self.width):
                    raise ValueError(f"{name.title()} cell {cell} is outside the grid.")
        if self.start in self.walls or self.start in self.traps:
            raise ValueError("The start position cannot be a wall or trap.")
        if self.goal in self.walls or self.goal in self.traps:
            raise ValueError("The goal position cannot be a wall or trap.")
        if self.walls & self.traps:
            raise ValueError("A cell cannot be both a wall and a trap.")

    def _get_obs(self) -> np.ndarray:
        return np.asarray(self.agent_pos, dtype=np.int32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        """Reset the mouse to the start and return (observation, info)."""
        super().reset(seed=seed)
        self.agent_pos = self.start
        self.steps = 0
        self._episode_over = False

        info = {
            "position": self.agent_pos,
            "layout": self.layout_name,
            "steps": self.steps,
        }
        return self._get_obs(), info

    def step(self, action: int):
        """
        Apply one action and return the Gymnasium five-value step tuple:
        observation, reward, terminated, truncated, info.
        """
        if self._episode_over:
            raise RuntimeError("Episode is over. Call reset() before step().")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}; expected an integer in [0, 3].")

        self.steps += 1
        dr, dc = self.ACTIONS[int(action)]
        current_row, current_col = self.agent_pos
        next_pos = (current_row + dr, current_col + dc)

        reward = -1.0
        terminated = False
        event = "move"

        # Hitting a wall or attempting to leave the grid does not move the mouse.
        if not (
            0 <= next_pos[0] < self.height
            and 0 <= next_pos[1] < self.width
        ) or next_pos in self.walls:
            reward = -2.0
            event = "wall_collision"
        else:
            self.agent_pos = next_pos

            if next_pos in self.traps:
                reward = -100.0
                terminated = True
                event = "trap"
            elif next_pos == self.goal:
                reward = 100.0
                terminated = True
                event = "goal"

        truncated = self.steps >= self.max_steps and not terminated
        self._episode_over = terminated or truncated

        info = {
            "position": self.agent_pos,
            "event": event,
            "steps": self.steps,
            "layout": self.layout_name,
            "success": self.agent_pos == self.goal,
            "trap": event == "trap",
        }

        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self):
        """Return an ANSI representation of the current maze."""
        if self.render_mode != "ansi":
            return None

        rows = []
        for r in range(self.height):
            cells = []
            for c in range(self.width):
                pos = (r, c)
                if pos == self.agent_pos:
                    symbol = "M"  # Mouse
                elif pos == self.start:
                    symbol = "S"
                elif pos == self.goal:
                    symbol = "C"  # Cheese
                elif pos in self.walls:
                    symbol = "#"
                elif pos in self.traps:
                    symbol = "T"
                else:
                    symbol = "."
                cells.append(symbol)
            rows.append(" ".join(cells))
        return "\n".join(rows)

    def close(self):
        """No external resources need to be closed."""
        return None
