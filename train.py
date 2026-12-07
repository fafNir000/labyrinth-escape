"""
Training and comparison suite for Project 02: Labyrinth Escape.

Algorithms:
    1. Tabular Q-Learning (off-policy)
    2. Tabular SARSA (on-policy)

Experiments:
    - Multiple seeded runs with identical conditions.
    - Fixed epsilon vs. exponentially decayed epsilon.
    - Rolling-average learning curves with mean +/- standard deviation.
    - Greedy policy rollout visualization.
    - Generalization test: train on Layout A and evaluate on Layout B.

Run:
    pip install gymnasium numpy matplotlib
    python train.py

Optional:
    python train.py --episodes 1500 --seeds 5
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from env import LabyrinthEscapeEnv


# ---------------------------- Configuration ---------------------------- #

DEFAULT_CONFIG = {
    "episodes": 1500,
    "max_steps": 200,
    "alpha": 0.10,
    "gamma": 0.95,
    "epsilon_start": 1.0,
    "epsilon_min": 0.01,
    "epsilon_decay": 0.995,
    "fixed_epsilon": 0.10,
    "rolling_window": 30,
    "seeds": [11, 22, 33, 44, 55],
}

ACTION_NAMES = ["Up", "Down", "Left", "Right"]
N_ACTIONS = 4


def state_to_index(observation: np.ndarray, width: int) -> int:
    """Convert a (row, column) observation into a tabular state index."""
    row, col = int(observation[0]), int(observation[1])
    return row * width + col


def epsilon_for_episode(episode: int, config: dict, schedule: str) -> float:
    """Return the exploration probability for the selected schedule."""
    if schedule == "fixed":
        return float(config["fixed_epsilon"])
    if schedule == "exponential":
        value = config["epsilon_start"] * (config["epsilon_decay"] ** episode)
        return float(max(config["epsilon_min"], value))
    raise ValueError("schedule must be 'fixed' or 'exponential'.")


def choose_action(
    q_table: np.ndarray,
    state: int,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """Epsilon-greedy action selection with random tie-breaking."""
    if rng.random() < epsilon:
        return int(rng.integers(N_ACTIONS))

    values = q_table[state]
    best_actions = np.flatnonzero(np.isclose(values, np.max(values)))
    return int(rng.choice(best_actions))


# ------------------------------ Algorithms ----------------------------- #

def train_one_run(
    algorithm: str,
    layout: str,
    seed: int,
    config: dict,
    schedule: str = "exponential",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Train one tabular agent.

    Returns
    -------
    returns:
        Total reward for every training episode.
    q_table:
        Learned action-value table.
    """
    if algorithm not in ("q_learning", "sarsa"):
        raise ValueError("algorithm must be 'q_learning' or 'sarsa'.")

    env = LabyrinthEscapeEnv(
        layout=layout,
        max_steps=config["max_steps"],
    )
    rng = np.random.default_rng(seed)
    q_table = np.zeros((env.height * env.width, N_ACTIONS), dtype=np.float64)
    episode_returns = np.zeros(config["episodes"], dtype=np.float64)

    for episode in range(config["episodes"]):
        observation, _ = env.reset(seed=seed + episode)
        state = state_to_index(observation, env.width)
        epsilon = epsilon_for_episode(episode, config, schedule)

        action = choose_action(q_table, state, epsilon, rng)
        total_reward = 0.0

        for _ in range(config["max_steps"]):
            next_observation, reward, terminated, truncated, _ = env.step(action)
            next_state = state_to_index(next_observation, env.width)
            total_reward += reward

            if algorithm == "q_learning":
                # Off-policy TD target: max_a' Q(s', a').
                if terminated or truncated:
                    target = reward
                else:
                    target = reward + config["gamma"] * np.max(q_table[next_state])

                td_error = target - q_table[state, action]
                q_table[state, action] += config["alpha"] * td_error

                if terminated or truncated:
                    break

                next_action = choose_action(q_table, next_state, epsilon, rng)

            else:
                # On-policy SARSA target uses the action actually selected
                # by the current epsilon-greedy behavior policy.
                if terminated or truncated:
                    target = reward
                    td_error = target - q_table[state, action]
                    q_table[state, action] += config["alpha"] * td_error
                    break

                next_action = choose_action(q_table, next_state, epsilon, rng)
                target = reward + config["gamma"] * q_table[next_state, next_action]
                td_error = target - q_table[state, action]
                q_table[state, action] += config["alpha"] * td_error

            state, action = next_state, next_action

        episode_returns[episode] = total_reward

    env.close()
    return episode_returns, q_table


# ------------------------------- Evaluation ---------------------------- #

def greedy_rollout(
    q_table: np.ndarray,
    layout: str,
    max_steps: int = 200,
) -> dict:
    """Run a deterministic greedy policy and return its trajectory."""
    env = LabyrinthEscapeEnv(layout=layout, max_steps=max_steps)
    observation, _ = env.reset(seed=12345)
    trajectory = [tuple(map(int, observation))]
    total_reward = 0.0
    success = False
    trapped = False

    for _ in range(max_steps):
        state = state_to_index(observation, env.width)
        # np.argmax gives a deterministic greedy action.
        action = int(np.argmax(q_table[state]))
        observation, reward, terminated, truncated, info = env.step(action)
        trajectory.append(tuple(map(int, observation)))
        total_reward += reward

        if terminated or truncated:
            success = info.get("success", False)
            trapped = info.get("trap", False)
            break

    result = {
        "trajectory": trajectory,
        "return": total_reward,
        "success": success,
        "trap": trapped,
        "steps": len(trajectory) - 1,
    }
    env.close()
    return result


def evaluate_policy(
    q_table: np.ndarray,
    layout: str,
    episodes: int = 100,
    max_steps: int = 200,
) -> dict:
    """Evaluate a greedy policy over multiple deterministic-start episodes."""
    env = LabyrinthEscapeEnv(layout=layout, max_steps=max_steps)
    returns, successes, traps, lengths = [], [], [], []

    for episode in range(episodes):
        observation, _ = env.reset(seed=10_000 + episode)
        total_reward = 0.0
        success = False
        trap = False
        steps = 0

        for _ in range(max_steps):
            state = state_to_index(observation, env.width)
            action = int(np.argmax(q_table[state]))
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1

            if terminated or truncated:
                success = info.get("success", False)
                trap = info.get("trap", False)
                break

        returns.append(total_reward)
        successes.append(success)
        traps.append(trap)
        lengths.append(steps)

    env.close()
    return {
        "mean_return": float(np.mean(returns)),
        "success_rate": float(np.mean(successes)),
        "trap_rate": float(np.mean(traps)),
        "mean_steps": float(np.mean(lengths)),
    }


# --------------------------------- Plots ------------------------------- #

def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Compute a trailing rolling mean without changing array length."""
    values = np.asarray(values, dtype=np.float64)
    if window <= 1:
        return values.copy()
    result = np.empty_like(values)
    for i in range(len(values)):
        start = max(0, i - window + 1)
        result[i] = np.mean(values[start:i + 1])
    return result


def plot_learning_curves(
    results: Dict[str, List[np.ndarray]],
    config: dict,
    output_path: Path,
    title: str,
) -> None:
    """Plot rolling mean return with mean +/- one standard deviation."""
    plt.figure(figsize=(10, 6))

    for label, runs in results.items():
        smoothed = np.vstack([
            rolling_mean(run, config["rolling_window"]) for run in runs
        ])
        mean = np.mean(smoothed, axis=0)
        std = np.std(smoothed, axis=0)

        x = np.arange(1, len(mean) + 1)
        plt.plot(x, mean, label=label, linewidth=2)
        plt.fill_between(x, mean - std, mean + std, alpha=0.18)

    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel("Rolling average return")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_greedy_rollout(
    q_table: np.ndarray,
    layout: str,
    algorithm: str,
    output_path: Path,
    max_steps: int,
) -> dict:
    """Draw the maze, traps, walls, goal, and greedy mouse trajectory."""
    env = LabyrinthEscapeEnv(layout=layout, max_steps=max_steps)
    rollout = greedy_rollout(q_table, layout, max_steps)
    trajectory = rollout["trajectory"]

    grid = np.zeros((env.height, env.width), dtype=float)
    for r, c in env.walls:
        grid[r, c] = 1
    for r, c in env.traps:
        grid[r, c] = 2
    grid[env.goal] = 3

    plt.figure(figsize=(7, 7))
    plt.imshow(grid, cmap="Pastel1", vmin=0, vmax=3)

    if trajectory:
        rows = [p[0] for p in trajectory]
        cols = [p[1] for p in trajectory]
        plt.plot(cols, rows, marker="o", linewidth=2, markersize=4, label="Greedy path")
        plt.scatter(cols[0], rows[0], marker="s", s=100, label="Start")
        plt.scatter(cols[-1], rows[-1], marker="*", s=180, label="Final position")

    # Add readable cell labels.
    for r in range(env.height):
        for c in range(env.width):
            pos = (r, c)
            if pos in env.walls:
                label = "#"
            elif pos in env.traps:
                label = "T"
            elif pos == env.goal:
                label = "C"
            elif pos == env.start:
                label = "S"
            else:
                label = ""
            if label:
                plt.text(c, r, label, ha="center", va="center", fontsize=9)

    plt.xticks(range(env.width))
    plt.yticks(range(env.height))
    plt.gca().invert_yaxis()
    plt.grid(alpha=0.35)
    plt.title(
        f"{algorithm} — Layout {layout}\n"
        f"Return={rollout['return']:.1f}, success={rollout['success']}, "
        f"steps={rollout['steps']}"
    )
    plt.xlabel("Column")
    plt.ylabel("Row")
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()
    env.close()
    return rollout


# ---------------------------- Experiment runner ------------------------ #

def run_comparison(config: dict, output_dir: Path) -> dict:
    """Run Q-Learning and SARSA with exponential epsilon decay."""
    output_dir.mkdir(parents=True, exist_ok=True)
    algorithms = {
        "Q-Learning": "q_learning",
        "SARSA": "sarsa",
    }
    results = {}
    final_tables = {}

    for label, algorithm in algorithms.items():
        print(f"\nTraining {label} on Layout A...")
        runs = []
        tables = []

        for seed in config["seeds"]:
            returns, q_table = train_one_run(
                algorithm=algorithm,
                layout="A",
                seed=seed,
                config=config,
                schedule="exponential",
            )
            runs.append(returns)
            tables.append(q_table)
            print(f"  seed={seed}: final-100 mean return="
                  f"{np.mean(returns[-100:]):.2f}")

        results[label] = runs
        # Select the table from the run with the highest final-100 mean return.
        best_idx = int(np.argmax([np.mean(run[-100:]) for run in runs]))
        final_tables[algorithm] = tables[best_idx]

        plot_greedy_rollout(
            final_tables[algorithm],
            layout="A",
            algorithm=label,
            output_path=output_dir / f"greedy_{algorithm}_layout_A.png",
            max_steps=config["max_steps"],
        )

    plot_learning_curves(
        results,
        config,
        output_dir / "learning_curves_q_learning_vs_sarsa.png",
        "Q-Learning vs SARSA — Layout A",
    )

    # Generalization: policies trained on A are tested without further learning on B.
    print("\nGeneralization test: train on Layout A, evaluate greedily on Layout B")
    generalization = {}
    for label, algorithm in algorithms.items():
        metrics = evaluate_policy(
            final_tables[algorithm],
            layout="B",
            episodes=100,
            max_steps=config["max_steps"],
        )
        generalization[label] = metrics
        print(f"  {label}: success={metrics['success_rate']:.1%}, "
              f"trap={metrics['trap_rate']:.1%}, "
              f"mean return={metrics['mean_return']:.2f}")

        plot_greedy_rollout(
            final_tables[algorithm],
            layout="B",
            algorithm=f"{label} (trained on A)",
            output_path=output_dir / f"generalization_{algorithm}_layout_B.png",
            max_steps=config["max_steps"],
        )

    return {
        "learning_curves": results,
        "q_tables": final_tables,
        "generalization": generalization,
    }


def run_epsilon_ablation(config: dict, output_dir: Path) -> None:
    """
    Compare fixed epsilon=0.1 against exponential decay for both algorithms.
    This addresses the exploration-annealing experiment in the project brief.
    """
    results = {}

    for label, algorithm in (
        ("Q-Learning", "q_learning"),
        ("SARSA", "sarsa"),
    ):
        for schedule, schedule_label in (
            ("fixed", "fixed epsilon=0.1"),
            ("exponential", "exponential epsilon decay"),
        ):
            key = f"{label} — {schedule_label}"
            runs = []
            for seed in config["seeds"]:
                returns, _ = train_one_run(
                    algorithm=algorithm,
                    layout="A",
                    seed=seed,
                    config=config,
                    schedule=schedule,
                )
                runs.append(returns)
            results[key] = runs

    plot_learning_curves(
        results,
        config,
        output_dir / "epsilon_ablation.png",
        "Exploration Schedule Ablation — Layout A",
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train and compare RL agents in Labyrinth Escape.")
    parser.add_argument("--episodes", type=int, default=DEFAULT_CONFIG["episodes"])
    parser.add_argument("--seeds", type=int, default=len(DEFAULT_CONFIG["seeds"]))
    parser.add_argument("--max-steps", type=int, default=DEFAULT_CONFIG["max_steps"])
    parser.add_argument("--output-dir", type=str, default="plots")
    parser.add_argument(
        "--skip-ablation",
        action="store_true",
        help="Skip the fixed-vs-decayed epsilon experiment.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.episodes <= 0 or args.seeds <= 0 or args.max_steps <= 0:
        raise ValueError("episodes, seeds, and max-steps must be positive.")

    config = dict(DEFAULT_CONFIG)
    config["episodes"] = args.episodes
    config["max_steps"] = args.max_steps
    config["seeds"] = [11 + 11 * i for i in range(args.seeds)]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_comparison(config, output_dir)
    if not args.skip_ablation:
        print("\nRunning epsilon ablation...")
        run_epsilon_ablation(config, output_dir)

    print(f"\nFinished. Figures were saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
