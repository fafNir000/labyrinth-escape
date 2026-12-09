"""
train.py -- Project 02: Labyrinth Escape -- Tabular Q-Learning vs. SARSA
=========================================================================

Training & comparison suite for :class:`env.LabyrinthEscapeEnv`.

Algorithms (identical hyper-parameters and identical random seeds)
-----------------------------------------------------------------
* Q-Learning (off-policy TD control)
      Q(S,A) <- Q(S,A) + alpha * [R + gamma * max_a Q(S',a) - Q(S,A)]
* SARSA (on-policy TD control), A' ~ eps-greedy(Q)(S') chosen BEFORE the update
      Q(S,A) <- Q(S,A) + alpha * [R + gamma * Q(S',A') - Q(S,A)]
  For terminal S' (cheese / trap) the target is just R (no bootstrap).
  On time-limit truncation S' is NOT terminal, so both methods still bootstrap.

Experiments (project brief Sec. 3 and Sec. 5)
--------------------------------------------
  main            Layout A, eps decayed 1.0 -> 0.01: learning curves (mean +- std
                  over seeds, rolling average), value convergence to V*, policy
                  stability, greedy policy maps, state-visitation heatmaps.
  cliff           (Mandatory 1) Cliff-style trap routing: fixed eps = 0.1 ->
                  SARSA takes the longer safe corridor, Q-Learning the trap edge.
  epsilon         (Mandatory 2) Fixed eps 0.1 vs. exponential decay 1.0 -> 0.01:
                  survival rate during early training.
  generalization  (Mandatory 3) Train on Layout A, test greedy policy on Layout B
                  (shifted traps) + failure-mode analysis.
  sweep           alpha / gamma / epsilon-decay sensitivity (value convergence,
                  trajectory stability, policy quality) under identical seeds.

Outputs: figures + summary.json + sweep_summary.csv + q_tables_main.npz in plots/.

Usage
-----
  python train.py                                  # every experiment
  python train.py --experiments cliff epsilon      # a subset
  python train.py --quick                          # fast smoke test
  python train.py --seeds 5 --alpha 0.2 --gamma 0.95
  python train.py --config my_config.json          # deep-merged into CONFIG
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import time
import warnings
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless backend: figures are only saved to disk
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from env import ACTION_DELTAS, LabyrinthEscapeEnv  # noqa: E402

# =========================================================================== #
# 1. Configurable hyper-parameter dictionaries                                #
# =========================================================================== #
EPS_FIXED: Dict[str, Any] = {"schedule": "fixed", "value": 0.1}
EPS_DECAY: Dict[str, Any] = {"schedule": "exp_decay", "start": 1.0, "end": 0.01, "decay_episodes": 300}

# Same values for both learners -> fair comparison (override per algorithm if wanted).
BASE_HPARAMS: Dict[str, Any] = {
    "alpha": 0.1,        # learning rate
    "gamma": 0.99,       # discount factor
    "q_init": 0.0,       # initial Q-values
    "epsilon": EPS_DECAY,
}

CONFIG: Dict[str, Any] = {
    "seeds": list(range(10)),     # identical seeds for every algorithm / condition
    "rolling_window": 50,         # rolling-average window (brief: 25-50 episodes)
    "max_steps": 200,             # truncation horizon (brief)
    "eval_every": 10,             # greedy-policy snapshot period (episodes)
    "plots_dir": "plots",
    "algorithms": ["q_learning", "sarsa"],
    "hparams": {
        "q_learning": copy.deepcopy(BASE_HPARAMS),
        "sarsa": copy.deepcopy(BASE_HPARAMS),
    },
    "experiments": {
        "main": {"layout": "A", "episodes": 800, "epsilon": EPS_DECAY},
        "cliff": {
            "layout": "cliff",
            "episodes": 500,
            "epsilon": EPS_FIXED,                 # the classic setting of the demo
            "contrast_epsilon": EPS_DECAY,        # eps annealed to 0.01 (contrast run)
            # Same for BOTH learners. alpha=0.1 is too slow for SARSA's on-policy
            # values to settle within 500 episodes on this layout; alpha=0.3 converges
            # for every seed. (Per-experiment overrides take precedence over --alpha.)
            "hparams_override": {"alpha": 0.3},
        },
        "epsilon": {
            "layout": "A",
            "episodes": 600,
            "early_episodes": 200,               # "early training" window
            "schedules": {
                "fixed eps=0.1": EPS_FIXED,
                "exp decay 1.0->0.01": EPS_DECAY,
            },
        },
        "generalization": {
            "train_layout": "A",
            "test_layout": "B",
            "episodes": 800,
            "epsilon": EPS_DECAY,
            "eval_epsilon": 0.05,                # extra stochastic test (robustness)
            "eval_episodes": 100,
        },
        "sweep": {
            "layout": "A",
            "episodes": 500,
            "n_seeds": 5,                        # first n seeds of CONFIG["seeds"]
            "grid": {
                "alpha": [0.05, 0.1, 0.3, 0.5],
                "gamma": [0.9, 0.95, 0.99],
                "epsilon": {
                    "fixed 0.1": EPS_FIXED,
                    "decay over 100 ep": {"schedule": "exp_decay", "start": 1.0, "end": 0.01, "decay_episodes": 100},
                    "decay over 300 ep": {"schedule": "exp_decay", "start": 1.0, "end": 0.01, "decay_episodes": 300},
                },
            },
        },
    },
}

ALGO_LABELS = {"q_learning": "Q-Learning", "sarsa": "SARSA"}
ALGO_COLORS = {"q_learning": "tab:blue", "sarsa": "tab:orange"}
OUTCOME_GOAL, OUTCOME_TRAP, OUTCOME_TIMEOUT = 0, 1, 2
OUTCOME_NAMES = {OUTCOME_GOAL: "goal", OUTCOME_TRAP: "trap", OUTCOME_TIMEOUT: "timeout"}


# =========================================================================== #
# 2. Utilities                                                                #
# =========================================================================== #
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def deep_update(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``new`` into ``base`` (in place) and return ``base``."""
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def epsilon_by_episode(eps_cfg: Dict[str, Any], episode: int) -> float:
    """Exploration rate for a (0-based) episode index.

    * fixed     : eps = value
    * exp_decay : eps = max(end, start * d**episode),  d = (end/start)**(1/decay_episodes)
                  -> exactly ``end`` after ``decay_episodes`` episodes.
    """
    kind = eps_cfg["schedule"]
    if kind == "fixed":
        return float(eps_cfg["value"])
    if kind == "exp_decay":
        start, end = float(eps_cfg["start"]), float(eps_cfg["end"])
        n = max(1, int(eps_cfg["decay_episodes"]))
        decay = (end / start) ** (1.0 / n)
        return float(max(end, start * decay ** episode))
    raise ValueError(f"Unknown epsilon schedule '{kind}'")


def eps_label(eps_cfg: Dict[str, Any]) -> str:
    if eps_cfg["schedule"] == "fixed":
        return f"fixed eps={eps_cfg['value']}"
    return f"eps {eps_cfg['start']}->{eps_cfg['end']} over {eps_cfg['decay_episodes']} ep"


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing rolling mean (expanding window for the first ``window-1`` points)."""
    x = np.asarray(x, dtype=np.float64)
    csum = np.concatenate(([0.0], np.cumsum(x)))
    idx = np.arange(len(x))
    lo = np.maximum(0, idx - window + 1)
    return (csum[idx + 1] - csum[lo]) / (idx + 1 - lo)


def make_env(layout, max_steps: int) -> LabyrinthEscapeEnv:
    return LabyrinthEscapeEnv(layout=layout, max_steps=max_steps)


def reachable_nonterminal_states(env: LabyrinthEscapeEnv) -> np.ndarray:
    """States reachable from the start without entering a terminal tile."""
    seen = {env.start}
    stack = [env.start]
    while stack:
        p = stack.pop()
        for a in range(4):
            nxt, _, term, _ = env.model_step(p, a)
            if not term and nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return np.array(sorted(env.pos_to_state(p) for p in seen), dtype=np.int64)


def value_iteration(env: LabyrinthEscapeEnv, gamma: float, tol: float = 1e-10, max_iter: int = 100_000):
    """Optimal V*, Q* from the env's own model (used to measure value convergence)."""
    nS, nA = env.n_states, 4
    nonterminal = [p for p in env.free_cells() if not env.is_terminal_pos(p)]
    # transitions[s][a] = list of (prob, s', r, terminated)
    transitions: Dict[int, List[List[Tuple[float, int, float, bool]]]] = {}
    for p in nonterminal:
        s = env.pos_to_state(p)
        transitions[s] = []
        for a in range(nA):
            outs = []
            for a_exec, prob in enumerate(env.action_probs(a)):
                if prob <= 0.0:
                    continue
                nxt, r, term, _ = env.model_step(p, a_exec)
                outs.append((float(prob), env.pos_to_state(nxt), float(r), bool(term)))
            transitions[s].append(outs)
    V = np.zeros(nS)
    Q = np.zeros((nS, nA))
    for _ in range(max_iter):
        delta = 0.0
        for s, acts in transitions.items():
            for a, outs in enumerate(acts):
                Q[s, a] = sum(p * (r + (0.0 if t else gamma * V[s2])) for p, s2, r, t in outs)
            v_new = Q[s].max()
            delta = max(delta, abs(v_new - V[s]))
            V[s] = v_new
        if delta < tol:
            break
    return V, Q


# =========================================================================== #
# 3. Agents                                                                   #
# =========================================================================== #
class TabularAgent:
    """Shared epsilon-greedy tabular agent (Q-table indexed by grid cell)."""

    name = "tabular"
    on_policy = False

    def __init__(self, n_states: int, n_actions: int, alpha: float, gamma: float,
                 rng: np.random.Generator, q_init: float = 0.0):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        self.n_actions = n_actions
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.rng = rng
        self.Q = np.full((n_states, n_actions), float(q_init), dtype=np.float64)

    def greedy_action(self, s: int) -> int:
        """argmax_a Q(s, a) with uniformly random tie-breaking."""
        q = self.Q[s]
        best = np.flatnonzero(q == q.max())
        return int(best[0]) if best.size == 1 else int(self.rng.choice(best))

    def act(self, s: int, epsilon: float) -> int:
        """epsilon-greedy behaviour policy."""
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(s)

    def td_target(self, r: float, s2: int, terminated: bool, a2: Optional[int]) -> float:
        raise NotImplementedError

    def update(self, s: int, a: int, r: float, s2: int, terminated: bool, a2: Optional[int] = None) -> float:
        """One TD(0) update; returns the TD error delta."""
        delta = self.td_target(r, s2, terminated, a2) - self.Q[s, a]
        self.Q[s, a] += self.alpha * delta
        return float(delta)


class QLearningAgent(TabularAgent):
    """Off-policy TD control: bootstrap on the greedy (max) action value."""

    name = "q_learning"
    on_policy = False

    def td_target(self, r, s2, terminated, a2=None):
        return r if terminated else r + self.gamma * float(np.max(self.Q[s2]))


class SarsaAgent(TabularAgent):
    """On-policy TD control: bootstrap on the action A' actually taken in S'."""

    name = "sarsa"
    on_policy = True

    def td_target(self, r, s2, terminated, a2=None):
        if terminated:
            return r
        if a2 is None:
            raise ValueError("SARSA needs the next action A' for a non-terminal transition.")
        return r + self.gamma * float(self.Q[s2, a2])


AGENTS = {"q_learning": QLearningAgent, "sarsa": SarsaAgent}


def make_agent(algo: str, env: LabyrinthEscapeEnv, hp: Dict[str, Any], rng: np.random.Generator) -> TabularAgent:
    if algo not in AGENTS:
        raise ValueError(f"Unknown algorithm '{algo}'. Choose from {sorted(AGENTS)}")
    return AGENTS[algo](env.n_states, int(env.action_space.n), hp["alpha"], hp["gamma"], rng, hp.get("q_init", 0.0))


# =========================================================================== #
# 4. Rollouts / evaluation                                                    #
# =========================================================================== #
def greedy_actions(Q: np.ndarray) -> np.ndarray:
    """Deterministic greedy policy (first index on ties) used for evaluation."""
    return np.argmax(Q, axis=1)


def rollout(env: LabyrinthEscapeEnv, Q: np.ndarray, epsilon: float = 0.0,
            rng: Optional[np.random.Generator] = None) -> Dict[str, Any]:
    """Run one episode with the (epsilon-)greedy policy derived from Q (no learning)."""
    obs, info = env.reset()
    path = [info["pos"]]
    total = 0.0
    terminated = truncated = False
    while not (terminated or truncated):
        s = env.obs_to_state(obs)
        if epsilon > 0.0 and rng is not None and rng.random() < epsilon:
            a = int(rng.integers(4))
        else:
            a = int(np.argmax(Q[s]))
        obs, r, terminated, truncated, info = env.step(a)
        total += r
        path.append(info["pos"])
    if info["event"] == "goal":
        outcome = OUTCOME_GOAL
    elif terminated:
        outcome = OUTCOME_TRAP
    else:
        outcome = OUTCOME_TIMEOUT
    return {"path": path, "return": total, "outcome": outcome, "length": len(path) - 1,
            "final_pos": info["pos"]}


# =========================================================================== #
# 5. Training (one algorithm, one seed)                                       #
# =========================================================================== #
def train_single(algo: str, layout, hp: Dict[str, Any], episodes: int, seed: int,
                 max_steps: int, eval_every: int) -> Dict[str, Any]:
    seed_everything(seed)
    env = make_env(layout, max_steps)
    eval_env = make_env(layout, max_steps)
    rng = np.random.default_rng(seed)           # identical stream for both algorithms
    agent = make_agent(algo, env, hp, rng)
    env.action_space.seed(seed)
    eval_env.reset(seed=seed)

    v_star, _ = value_iteration(env, hp["gamma"])
    eval_states = reachable_nonterminal_states(env)
    start_state = env.pos_to_state(env.start)

    returns = np.zeros(episodes)
    lengths = np.zeros(episodes, dtype=np.int32)
    outcomes = np.zeros(episodes, dtype=np.int8)
    eps_used = np.zeros(episodes)
    mean_abs_td = np.zeros(episodes)
    visits = np.zeros(env.n_states, dtype=np.int64)

    snap_ep, snap_ret, snap_succ, snap_len, snap_change, snap_rmse, snap_vstart = [], [], [], [], [], [], []
    prev_policy = None

    for ep in range(episodes):
        eps = epsilon_by_episode(hp["epsilon"], ep)
        obs, info = env.reset(seed=seed if ep == 0 else None)
        s = env.obs_to_state(obs)
        visits[s] += 1
        a = agent.act(s, eps)
        total, td_abs, n = 0.0, 0.0, 0
        while True:
            obs2, r, terminated, truncated, info = env.step(a)
            s2 = env.obs_to_state(obs2)
            visits[s2] += 1
            if agent.on_policy:
                # SARSA: choose A' from S' with the behaviour policy, then update with Q(S',A')
                a2 = None if terminated else agent.act(s2, eps)
                delta = agent.update(s, a, r, s2, terminated, a2)
            else:
                # Q-Learning: update with max_a Q(S',a), then choose the next action
                delta = agent.update(s, a, r, s2, terminated)
                a2 = None if (terminated or truncated) else agent.act(s2, eps)
            total += r
            td_abs += abs(delta)
            n += 1
            if terminated or truncated:
                break
            s, a = s2, a2

        returns[ep] = total
        lengths[ep] = n
        eps_used[ep] = eps
        mean_abs_td[ep] = td_abs / max(n, 1)
        if info["event"] == "goal":
            outcomes[ep] = OUTCOME_GOAL
        elif terminated:
            outcomes[ep] = OUTCOME_TRAP
        else:
            outcomes[ep] = OUTCOME_TIMEOUT

        # ---- greedy snapshot: policy quality, value convergence, stability ----
        if (ep + 1) % eval_every == 0 or ep == episodes - 1:
            ro = rollout(eval_env, agent.Q)
            policy = greedy_actions(agent.Q)[eval_states]
            change = np.nan if prev_policy is None else float(np.mean(policy != prev_policy))
            prev_policy = policy
            v_hat = agent.Q[eval_states].max(axis=1)
            snap_ep.append(ep + 1)
            snap_ret.append(ro["return"])
            snap_succ.append(float(ro["outcome"] == OUTCOME_GOAL))
            snap_len.append(ro["length"])
            snap_change.append(change)
            snap_rmse.append(float(np.sqrt(np.mean((v_hat - v_star[eval_states]) ** 2))))
            snap_vstart.append(float(agent.Q[start_state].max()))

    final = rollout(eval_env, agent.Q)
    return {
        "returns": returns, "lengths": lengths, "outcomes": outcomes, "epsilon": eps_used,
        "mean_abs_td": mean_abs_td, "visits": visits, "Q": agent.Q.copy(),
        "snap_episodes": np.array(snap_ep), "greedy_return": np.array(snap_ret),
        "greedy_success": np.array(snap_succ), "greedy_length": np.array(snap_len),
        "policy_change": np.array(snap_change), "value_rmse": np.array(snap_rmse),
        "v_start": np.array(snap_vstart), "v_star_start": float(v_star[start_state]),
        "final_rollout": final,
    }


_RUN_CACHE: Dict[str, Dict[str, Any]] = {}


def run_seeds(algo: str, layout, hp: Dict[str, Any], episodes: int, seeds: Sequence[int],
              cfg: Dict[str, Any], tag: str = "") -> Dict[str, Any]:
    """Train ``algo`` once per seed and stack the per-episode metrics -> (n_seeds, T)."""
    key = json.dumps([algo, layout, hp, episodes, list(seeds), cfg["max_steps"], cfg["eval_every"]],
                     sort_keys=True, default=str)
    if key in _RUN_CACHE:
        return _RUN_CACHE[key]
    t0 = time.time()
    runs = [train_single(algo, layout, hp, episodes, s, cfg["max_steps"], cfg["eval_every"]) for s in seeds]
    stacked: Dict[str, Any] = {"algo": algo, "layout": layout, "hp": hp, "seeds": list(seeds), "runs": runs}
    for k in ("returns", "lengths", "outcomes", "epsilon", "mean_abs_td", "visits", "greedy_return",
              "greedy_success", "greedy_length", "policy_change", "value_rmse", "v_start"):
        stacked[k] = np.stack([r[k] for r in runs])
    stacked["snap_episodes"] = runs[0]["snap_episodes"]
    stacked["Q"] = [r["Q"] for r in runs]
    stacked["final_rollouts"] = [r["final_rollout"] for r in runs]
    stacked["v_star_start"] = runs[0]["v_star_start"]
    print(f"    trained {ALGO_LABELS[algo]:10s} {tag:28s} {len(seeds)} seeds x {episodes} ep "
          f"in {time.time() - t0:5.1f}s")
    _RUN_CACHE[key] = stacked
    return stacked


def algo_hp(cfg: Dict[str, Any], algo: str, **overrides) -> Dict[str, Any]:
    hp = copy.deepcopy(cfg["hparams"][algo])
    hp.update(copy.deepcopy(overrides))
    return hp


# =========================================================================== #
# 6. Metrics                                                                  #
# =========================================================================== #
def episodes_to_stable_greedy_success(res: Dict[str, Any]) -> np.ndarray:
    """Per seed: first snapshot episode after which the greedy policy ALWAYS reaches the cheese."""
    out = []
    for succ in res["greedy_success"]:
        idx = np.nan
        for i in range(len(succ)):
            if np.all(succ[i:] == 1.0):
                idx = float(res["snap_episodes"][i])
                break
        out.append(idx)
    return np.array(out)


def summarize(res: Dict[str, Any], env: LabyrinthEscapeEnv, last: int = 100) -> Dict[str, Any]:
    T = res["returns"].shape[1]
    last = min(last, T)
    final_ret = res["returns"][:, -last:].mean(axis=1)
    succ_last = (res["outcomes"][:, -last:] == OUTCOME_GOAL).mean(axis=1)
    trap_total = (res["outcomes"] == OUTCOME_TRAP).sum(axis=1)
    fr = res["final_rollouts"]
    greedy_success = np.array([r["outcome"] == OUTCOME_GOAL for r in fr], dtype=float)
    greedy_len = np.array([r["length"] for r in fr], dtype=float)
    greedy_ret = np.array([r["return"] for r in fr], dtype=float)
    edge = []
    for r in fr:
        cells = r["path"][1:-1] if r["outcome"] == OUTCOME_GOAL else r["path"][1:]
        cells = [p for p in cells if p not in env.traps]
        edge.append(np.mean([env.trap_adjacent(p) for p in cells]) if cells else np.nan)
    conv = episodes_to_stable_greedy_success(res)
    n_last_snaps = max(1, len(res["snap_episodes"]) // 5)
    return {
        "online_return_last%d_mean" % last: float(final_ret.mean()),
        "online_return_last%d_std" % last: float(final_ret.std()),
        "online_success_last%d" % last: float(succ_last.mean()),
        "trap_deaths_total_mean": float(trap_total.mean()),
        "greedy_success_rate": float(greedy_success.mean()),
        "greedy_return_mean": float(greedy_ret.mean()),
        "greedy_return_std": float(greedy_ret.std()),
        "greedy_path_length_mean": float(greedy_len[greedy_success == 1].mean()) if greedy_success.any() else float("nan"),
        "greedy_trap_edge_fraction": float(np.nanmean(edge)) if not np.all(np.isnan(edge)) else float("nan"),
        "episodes_to_stable_greedy_success_mean": float(np.nanmean(conv)) if not np.all(np.isnan(conv)) else float("nan"),
        "seeds_converged": int(np.sum(~np.isnan(conv))),
        "value_rmse_final_mean": float(res["value_rmse"][:, -1].mean()),
        "policy_change_last20pct_mean": float(np.nanmean(res["policy_change"][:, -n_last_snaps:])),
        "v_start_final_mean": float(res["v_start"][:, -1].mean()),
        "v_start_final_std": float(res["v_start"][:, -1].std()),
        "v_star_start": float(res["v_star_start"]),
    }


# =========================================================================== #
# 7. Plotting helpers                                                         #
# =========================================================================== #
def plot_mean_std(ax, data: np.ndarray, label: str, color, window: Optional[int], x=None, alpha=0.2):
    """Per-seed rolling average, then mean +- std across seeds."""
    data = np.asarray(data, dtype=np.float64)
    if window and window > 1:
        data = np.stack([rolling_mean(row, window) for row in data])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN columns (first snapshot)
        mean, std = np.nanmean(data, axis=0), np.nanstd(data, axis=0)
    x = np.arange(1, data.shape[1] + 1) if x is None else x
    ax.plot(x, mean, color=color, label=label, lw=1.8)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=alpha, lw=0)


def draw_maze(ax, env: LabyrinthEscapeEnv, Q: Optional[np.ndarray] = None,
              paths: Optional[List[List[Tuple[int, int]]]] = None, title: str = "",
              ghost_traps: Optional[set] = None, value_range: Optional[Tuple[float, float]] = None,
              cmap: str = "viridis", show_arrows: bool = True, heat: Optional[np.ndarray] = None,
              heat_label: str = ""):
    """Maze + greedy value heatmap V(s)=max_a Q(s,a) + greedy arrows + trajectories."""
    H, W = env.H, env.W
    img = np.full((H, W), np.nan)
    if heat is not None:
        img = heat.reshape(H, W).astype(float).copy()
    elif Q is not None:
        img = Q.max(axis=1).reshape(H, W).copy()
    for (r, c) in env.walls | env.traps | {env.goal}:
        img[r, c] = np.nan
    vmin, vmax = value_range if value_range else (np.nanmin(img) if np.isfinite(img).any() else 0,
                                                  np.nanmax(img) if np.isfinite(img).any() else 1)
    im = ax.imshow(np.ma.masked_invalid(img), cmap=cmap, vmin=vmin, vmax=vmax, origin="upper",
                   extent=(-0.5, W - 0.5, H - 0.5, -0.5))
    if Q is not None or heat is not None:
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(heat_label if heat is not None else "V(s) = max_a Q(s,a)", fontsize=8)
    for (r, c) in env.walls:
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, color="0.15"))
    for (r, c) in env.traps:
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, color="tab:red"))
        ax.text(c, r, "T", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    if ghost_traps:
        for (r, c) in ghost_traps - env.traps:
            ax.add_patch(Rectangle((c - 0.45, r - 0.45), 0.9, 0.9, fill=False, ec="tab:red", ls="--", lw=1.2))
    gr, gc = env.goal
    ax.add_patch(Rectangle((gc - 0.5, gr - 0.5), 1, 1, color="gold"))
    ax.text(gc, gr, "G", ha="center", va="center", fontsize=10, fontweight="bold")
    sr, sc = env.start
    ax.add_patch(Rectangle((sc - 0.5, sr - 0.5), 1, 1, fill=False, ec="deepskyblue", lw=2.5))
    ax.text(sc, sr - 0.3, "S", ha="center", va="center", fontsize=8, color="deepskyblue", fontweight="bold")

    if Q is not None and show_arrows:
        pol = greedy_actions(Q)
        X, Y, U, V = [], [], [], []
        for (r, c) in env.free_cells():
            if env.is_terminal_pos((r, c)) or (r, c) in env.traps:
                continue
            dr, dc = ACTION_DELTAS[pol[env.pos_to_state((r, c))]]
            X.append(c); Y.append(r); U.append(dc); V.append(dr)
        ax.quiver(X, Y, U, V, angles="xy", scale_units="xy", scale=2.8, width=0.006,
                  color="white", alpha=0.85, pivot="middle")

    if paths:
        for i, path in enumerate(paths):
            pr = np.array([p[0] for p in path], dtype=float)
            pc = np.array([p[1] for p in path], dtype=float)
            jitter = 0.0 if len(paths) == 1 else (i - (len(paths) - 1) / 2) * 0.03
            lw, al = (2.6, 0.95) if i == 0 else (1.4, 0.45)
            ax.plot(pc + jitter, pr + jitter, "-", color="magenta", lw=lw, alpha=al)
            ax.plot(pc[-1] + jitter, pr[-1] + jitter, "o", color="magenta", ms=5, alpha=al)
    ax.set_xticks(range(W)); ax.set_yticks(range(H))
    ax.set_xticks(np.arange(-0.5, W, 1), minor=True); ax.set_yticks(np.arange(-0.5, H, 1), minor=True)
    ax.grid(which="minor", color="0.6", lw=0.4)
    ax.tick_params(which="both", length=0, labelsize=7)
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5)
    ax.set_title(title, fontsize=9)


def savefig(fig, path: str) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"    saved {path}")


def finish_axes(ax, xlabel: str, ylabel: str, title: str, legend: bool = True):
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    if legend:
        ax.legend(fontsize=8)


# =========================================================================== #
# 8. Experiments                                                              #
# =========================================================================== #
def experiment_main(cfg: Dict[str, Any], out: str) -> Dict[str, Any]:
    """Primary benchmark on Layout A: Q-Learning vs SARSA, eps decayed 1.0 -> 0.01."""
    ex = cfg["experiments"]["main"]
    w, seeds = cfg["rolling_window"], cfg["seeds"]
    env = make_env(ex["layout"], cfg["max_steps"])
    results = {a: run_seeds(a, ex["layout"], algo_hp(cfg, a, epsilon=ex["epsilon"]), ex["episodes"], seeds, cfg,
                            tag=f"main layout {ex['layout']}") for a in cfg["algorithms"]}

    fig, axes = plt.subplots(2, 4, figsize=(21, 8.5))
    for a, res in results.items():
        lab, col = ALGO_LABELS[a], ALGO_COLORS[a]
        se = res["snap_episodes"]
        plot_mean_std(axes[0, 0], res["returns"], lab, col, w)
        plot_mean_std(axes[0, 1], (res["outcomes"] == OUTCOME_GOAL).astype(float), lab, col, w)
        plot_mean_std(axes[0, 2], (res["outcomes"] == OUTCOME_TRAP).astype(float), lab, col, w)
        plot_mean_std(axes[0, 3], res["lengths"], lab, col, w)
        plot_mean_std(axes[1, 0], res["mean_abs_td"], lab, col, w)
        plot_mean_std(axes[1, 1], res["value_rmse"], lab, col, None, x=se)
        plot_mean_std(axes[1, 2], res["v_start"], lab, col, None, x=se)
        plot_mean_std(axes[1, 3], res["policy_change"], lab, col, None, x=se)
    axes[1, 2].axhline(results[cfg["algorithms"][0]]["v_star_start"], color="k", ls="--", lw=1, label="V*(start)")
    finish_axes(axes[0, 0], "episode", f"return (rolling {w})", "Episode return (mean ± std over seeds)")
    finish_axes(axes[0, 1], "episode", f"success rate (rolling {w})", "Reached the cheese")
    finish_axes(axes[0, 2], "episode", f"trap rate (rolling {w})", "Fell into a trap")
    finish_axes(axes[0, 3], "episode", f"steps (rolling {w})", "Episode length")
    finish_axes(axes[1, 0], "episode", f"mean |TD error| (rolling {w})", "TD-error magnitude")
    finish_axes(axes[1, 1], "episode", "RMSE( max_a Q , V* )", "Value error, all reachable states (incl. rarely visited)")
    finish_axes(axes[1, 2], "episode", "max_a Q(start, a)", "Start-state value vs V* (value iteration)")
    finish_axes(axes[1, 3], "episode", "fraction of states", f"Greedy-policy changes per {cfg['eval_every']} ep")
    fig.suptitle(f"Layout {ex['layout']}: Q-Learning vs SARSA ({len(seeds)} seeds, {eps_label(ex['epsilon'])}, "
                 f"alpha={cfg['hparams']['q_learning']['alpha']}, gamma={cfg['hparams']['q_learning']['gamma']})")
    savefig(fig, os.path.join(out, "main_learning_curves.png"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    vr = (min(np.min(r["Q"][0].max(axis=1)) for r in results.values()), env.reward_goal)
    for ax, (a, res) in zip(axes, results.items()):
        paths = [r["path"] for r in res["final_rollouts"]]
        draw_maze(ax, env, Q=res["Q"][0], paths=paths, value_range=vr,
                  title=f"{ALGO_LABELS[a]} greedy policy (arrows, seed {seeds[0]}) + greedy rollouts of all seeds")
    savefig(fig, os.path.join(out, "main_greedy_policy_rollouts.png"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, (a, res) in zip(axes, results.items()):
        heat = np.log10(1 + res["visits"].mean(axis=0))
        draw_maze(ax, env, heat=heat, cmap="magma", heat_label="log10(1 + visits)",
                  title=f"{ALGO_LABELS[a]}: state visitation during training (mean over seeds)")
    savefig(fig, os.path.join(out, "main_state_visitation.png"))

    np.savez(os.path.join(out, "q_tables_main.npz"),
             **{f"{a}_seed{s}": q for a, res in results.items() for s, q in zip(res["seeds"], res["Q"])})
    return {ALGO_LABELS[a]: summarize(res, env) for a, res in results.items()}


def experiment_cliff(cfg: Dict[str, Any], out: str) -> Dict[str, Any]:
    """Mandatory 1: cliff-style trap routing."""
    ex = cfg["experiments"]["cliff"]
    w, seeds = cfg["rolling_window"], cfg["seeds"]
    env = make_env(ex["layout"], cfg["max_steps"])
    conds = {"main": ex["epsilon"], "contrast": ex["contrast_epsilon"]}
    override = ex.get("hparams_override", {})
    results = {c: {a: run_seeds(a, ex["layout"], algo_hp(cfg, a, **{**override, "epsilon": e}), ex["episodes"],
                                seeds, cfg, tag=f"cliff {eps_label(e)}") for a in cfg["algorithms"]}
               for c, e in conds.items()}
    alpha_used = algo_hp(cfg, cfg["algorithms"][0], **override)["alpha"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for a, res in results["main"].items():
        plot_mean_std(axes[0], res["returns"], ALGO_LABELS[a], ALGO_COLORS[a], w)
        plot_mean_std(axes[1], (res["outcomes"] == OUTCOME_TRAP).astype(float), ALGO_LABELS[a], ALGO_COLORS[a], w)
        plot_mean_std(axes[2], res["greedy_return"], ALGO_LABELS[a], ALGO_COLORS[a], None, x=res["snap_episodes"])
    axes[0].set_ylim(bottom=max(axes[0].get_ylim()[0], -150))
    finish_axes(axes[0], "episode", f"online return (rolling {w})",
                f"Online return ({eps_label(ex['epsilon'])}, alpha={alpha_used})")
    finish_axes(axes[1], "episode", f"trap rate (rolling {w})", "Falls into traps during training")
    finish_axes(axes[2], "episode", "greedy return", "Greedy-policy return (evaluation, eps=0)")
    savefig(fig, os.path.join(out, "exp1_cliff_learning_curves.png"))

    fig, axes = plt.subplots(2, 2, figsize=(14, 6.4))
    for row, (c, e) in enumerate(conds.items()):
        for col, (a, res) in enumerate(results[c].items()):
            paths = [r["path"] for r in res["final_rollouts"]]
            s = summarize(res, env)
            draw_maze(axes[row, col], env, Q=res["Q"][0], paths=paths, value_range=(-20, env.reward_goal),
                      title=f"{ALGO_LABELS[a]} | trained with {eps_label(e)}\n"
                            f"greedy path {s['greedy_path_length_mean']:.1f} steps, "
                            f"{100 * s['greedy_trap_edge_fraction']:.0f}% of cells on the trap edge")
    savefig(fig, os.path.join(out, "exp1_cliff_greedy_paths.png"))
    return {c: {ALGO_LABELS[a]: summarize(res, env) for a, res in r.items()} for c, r in results.items()}


def experiment_epsilon(cfg: Dict[str, Any], out: str) -> Dict[str, Any]:
    """Mandatory 2: exploration annealing vs survival during early training."""
    ex = cfg["experiments"]["epsilon"]
    w, seeds = cfg["rolling_window"], cfg["seeds"]
    env = make_env(ex["layout"], cfg["max_steps"])
    early = min(ex["early_episodes"], ex["episodes"])
    results = {(name, a): run_seeds(a, ex["layout"], algo_hp(cfg, a, epsilon=e), ex["episodes"], seeds, cfg,
                                    tag=f"eps-study {name}")
               for name, e in ex["schedules"].items() for a in cfg["algorithms"]}
    styles = ["-", "--", ":", "-."]
    sched_names = list(ex["schedules"])

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for (name, a), res in results.items():
        ls = styles[sched_names.index(name) % len(styles)]
        survive = (res["outcomes"][:, :early] != OUTCOME_TRAP).astype(float)
        label = f"{ALGO_LABELS[a]} | {name}"
        sm = np.stack([rolling_mean(r, w) for r in survive])
        x = np.arange(1, early + 1)
        axes[0].plot(x, sm.mean(0), ls, color=ALGO_COLORS[a], label=label)
        axes[0].fill_between(x, sm.mean(0) - sm.std(0), sm.mean(0) + sm.std(0), color=ALGO_COLORS[a], alpha=0.12)
        deaths = np.cumsum(res["outcomes"][:, :early] == OUTCOME_TRAP, axis=1)
        axes[1].plot(x, deaths.mean(0), ls, color=ALGO_COLORS[a], label=label)
        axes[1].fill_between(x, deaths.mean(0) - deaths.std(0), deaths.mean(0) + deaths.std(0),
                             color=ALGO_COLORS[a], alpha=0.12)
    for name, e in ex["schedules"].items():
        ls = styles[sched_names.index(name) % len(styles)]
        axes[2].plot(np.arange(1, ex["episodes"] + 1),
                     [epsilon_by_episode(e, i) for i in range(ex["episodes"])], ls, color="k", label=name)
    axes[2].axvline(early, color="0.5", lw=0.8)
    finish_axes(axes[0], "episode", f"survival rate (rolling {w})", f"Survival (no trap) - first {early} episodes")
    finish_axes(axes[1], "episode", "cumulative trap deaths", "Cumulative trap deaths (mean ± std)")
    finish_axes(axes[2], "episode", "epsilon", "Exploration schedules")
    axes[2].set_yscale("log")
    savefig(fig, os.path.join(out, "exp2_epsilon_survival.png"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for (name, a), res in results.items():
        ls = styles[sched_names.index(name) % len(styles)]
        sm = np.stack([rolling_mean(r, w) for r in res["returns"]])
        axes[0].plot(np.arange(1, sm.shape[1] + 1), sm.mean(0), ls, color=ALGO_COLORS[a],
                     label=f"{ALGO_LABELS[a]} | {name}")
        axes[1].plot(res["snap_episodes"], np.nanmean(res["value_rmse"], axis=0), ls, color=ALGO_COLORS[a],
                     label=f"{ALGO_LABELS[a]} | {name}")
    finish_axes(axes[0], "episode", f"return (rolling {w}, mean over seeds)", "Return over full training")
    finish_axes(axes[1], "episode", "RMSE( max_a Q , V* )", "Value convergence")
    savefig(fig, os.path.join(out, "exp2_epsilon_returns.png"))

    summary = {}
    for (name, a), res in results.items():
        early_out = res["outcomes"][:, :early]
        s = summarize(res, env)
        s.update({
            f"survival_rate_first{early}": float((early_out != OUTCOME_TRAP).mean()),
            f"survival_rate_first{min(50, early)}": float((res["outcomes"][:, :min(50, early)] != OUTCOME_TRAP).mean()),
            f"trap_deaths_first{early}_mean": float((early_out == OUTCOME_TRAP).sum(axis=1).mean()),
            f"success_rate_first{early}": float((early_out == OUTCOME_GOAL).mean()),
        })
        summary[f"{ALGO_LABELS[a]} | {name}"] = s
    return summary


def experiment_generalization(cfg: Dict[str, Any], out: str) -> Dict[str, Any]:
    """Mandatory 3: train on Layout A, test the greedy policy on Layout B (shifted traps)."""
    ex = cfg["experiments"]["generalization"]
    seeds = cfg["seeds"]
    env_a = make_env(ex["train_layout"], cfg["max_steps"])
    env_b = make_env(ex["test_layout"], cfg["max_steps"])
    if env_a.H != env_b.H or env_a.W != env_b.W:
        raise ValueError("Train and test layouts must have the same grid size for tabular transfer.")
    results = {a: run_seeds(a, ex["train_layout"], algo_hp(cfg, a, epsilon=ex["epsilon"]), ex["episodes"], seeds,
                            cfg, tag=f"train on {ex['train_layout']}") for a in cfg["algorithms"]}

    summary: Dict[str, Any] = {}
    rates: Dict[Tuple[str, str, str], np.ndarray] = {}
    test_paths: Dict[Tuple[str, str], List] = {}
    for a, res in results.items():
        info: Dict[str, Any] = {}
        for lname, env in (("A", env_a), ("B", env_b)):
            env.reset(seed=seeds[0])
            greedy = [rollout(env, Q) for Q in res["Q"]]
            test_paths[(a, lname)] = [g["path"] for g in greedy]
            g_out = np.array([g["outcome"] for g in greedy])
            rng = np.random.default_rng(seeds[0])
            noisy = np.array([rollout(env, Q, ex["eval_epsilon"], rng)["outcome"]
                              for Q in res["Q"] for _ in range(ex["eval_episodes"])])
            for kind, arr in (("greedy", g_out), (f"eps={ex['eval_epsilon']}", noisy)):
                rates[(a, lname, kind)] = np.array([(arr == o).mean() for o in (0, 1, 2)])
            info[f"layout_{lname}"] = {
                "greedy_success_rate": float((g_out == OUTCOME_GOAL).mean()),
                "greedy_trap_rate": float((g_out == OUTCOME_TRAP).mean()),
                "greedy_timeout_rate": float((g_out == OUTCOME_TIMEOUT).mean()),
                "greedy_return_mean": float(np.mean([g["return"] for g in greedy])),
                f"eps{ex['eval_epsilon']}_success_rate": float((noisy == OUTCOME_GOAL).mean()),
                f"eps{ex['eval_epsilon']}_trap_rate": float((noisy == OUTCOME_TRAP).mean()),
                f"eps{ex['eval_epsilon']}_timeout_rate": float((noisy == OUTCOME_TIMEOUT).mean()),
            }
            if lname == "B":
                # ---- failure-mode analysis on the unseen layout ----
                killers = Counter(g["final_pos"] for g in greedy if g["outcome"] == OUTCOME_TRAP)
                loops = [g for g in greedy if g["outcome"] == OUTCOME_TIMEOUT]
                new_traps_on_path = Counter(
                    p for path in (r["path"] for r in res["final_rollouts"]) for p in path
                    if p in env_b.traps - env_a.traps)
                info["failure_modes"] = {
                    "killed_by_trap_cell": {str(k): v for k, v in killers.items()},
                    "timeouts_loops": len(loops),
                    "loop_cells": sorted({str(p) for g in loops for p in g["path"][-8:]}),
                    "A_greedy_paths_crossing_new_B_traps": {str(k): v for k, v in new_traps_on_path.items()},
                    "B_shortest_path_len": len(env_b.shortest_path) - 1,
                    "A_shortest_path_len": len(env_a.shortest_path) - 1,
                }
        summary[ALGO_LABELS[a]] = info

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for i, a in enumerate(results):
        for j, (lname, env) in enumerate((("A", env_a), ("B", env_b))):
            r = summary[ALGO_LABELS[a]][f"layout_{lname}"]
            draw_maze(axes[i, j], env, Q=results[a]["Q"][0], paths=test_paths[(a, lname)],
                      ghost_traps=env_a.traps if lname == "B" else None, show_arrows=True,
                      title=f"{ALGO_LABELS[a]} trained on {ex['train_layout']}, greedy test on {lname}: "
                            f"success {100 * r['greedy_success_rate']:.0f}%, trap {100 * r['greedy_trap_rate']:.0f}%, "
                            f"timeout {100 * r['greedy_timeout_rate']:.0f}%\n(dashed = trap positions of layout A)"
                            if lname == "B" else
                            f"{ALGO_LABELS[a]} trained on {ex['train_layout']}, greedy test on {lname}: "
                            f"success {100 * r['greedy_success_rate']:.0f}%")
    savefig(fig, os.path.join(out, "exp3_generalization_paths.png"))

    fig, ax = plt.subplots(figsize=(12, 4.8))
    labels, bottoms = [], []
    keys = list(rates.keys())
    colors = {0: "tab:green", 1: "tab:red", 2: "tab:gray"}
    for i, k in enumerate(keys):
        bottom = 0.0
        for o in (0, 1, 2):
            ax.bar(i, rates[k][o], bottom=bottom, color=colors[o],
                   label=OUTCOME_NAMES[o] if i == 0 else None)
            bottom += rates[k][o]
        labels.append(f"{ALGO_LABELS[k[0]]}\ntest {k[1]}\n{k[2]}")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(labels, fontsize=8)
    finish_axes(ax, "", "fraction of test episodes",
                f"Generalization: trained on {ex['train_layout']}, tested on A and B ({len(seeds)} seeds)")
    savefig(fig, os.path.join(out, "exp3_generalization_outcomes.png"))
    return summary


def experiment_sweep(cfg: Dict[str, Any], out: str) -> Dict[str, Any]:
    """alpha / gamma / epsilon-decay sensitivity under identical seeds (one factor at a time)."""
    ex = cfg["experiments"]["sweep"]
    w = cfg["rolling_window"]
    seeds = cfg["seeds"][: ex["n_seeds"]]
    env = make_env(ex["layout"], cfg["max_steps"])
    rows: List[Dict[str, Any]] = []
    for param, values in ex["grid"].items():
        items = list(values.items()) if isinstance(values, dict) else [(str(v), v) for v in values]
        fig, axes = plt.subplots(2, len(cfg["algorithms"]), figsize=(7 * len(cfg["algorithms"]), 8), squeeze=False)
        cmap = plt.get_cmap("viridis")
        for j, a in enumerate(cfg["algorithms"]):
            for k, (vname, v) in enumerate(items):
                hp = algo_hp(cfg, a, **{param: v})
                res = run_seeds(a, ex["layout"], hp, ex["episodes"], seeds, cfg, tag=f"sweep {param}={vname}")
                color = cmap(k / max(1, len(items) - 1))
                plot_mean_std(axes[0, j], res["returns"], f"{param}={vname}", color, w, alpha=0.08)
                plot_mean_std(axes[1, j], res["value_rmse"], f"{param}={vname}", color, None,
                              x=res["snap_episodes"], alpha=0.08)
                s = summarize(res, env)
                rows.append({"param": param, "value": vname, "algorithm": ALGO_LABELS[a], **s})
            finish_axes(axes[0, j], "episode", f"return (rolling {w})", f"{ALGO_LABELS[a]}: return vs {param}")
            finish_axes(axes[1, j], "episode", "RMSE( max_a Q , V* )", f"{ALGO_LABELS[a]}: value convergence vs {param}")
        fig.suptitle(f"Sensitivity to {param} (layout {ex['layout']}, {len(seeds)} identical seeds)")
        savefig(fig, os.path.join(out, f"sweep_{param}.png"))

    csv_path = os.path.join(out, "sweep_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"    saved {csv_path}")
    return {f"{r['algorithm']} | {r['param']}={r['value']}": {k: v for k, v in r.items()
                                                             if k not in ("param", "value", "algorithm")}
            for r in rows}


EXPERIMENTS = {
    "main": experiment_main,
    "cliff": experiment_cliff,
    "epsilon": experiment_epsilon,
    "generalization": experiment_generalization,
    "sweep": experiment_sweep,
}


# =========================================================================== #
# 9. CLI                                                                      #
# =========================================================================== #
def build_config(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = copy.deepcopy(CONFIG)
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            deep_update(cfg, json.load(f))
    if args.quick:
        cfg["seeds"] = cfg["seeds"][:3]
        for ex in cfg["experiments"].values():
            if "episodes" in ex:
                ex["episodes"] = min(ex["episodes"], 300)
        cfg["experiments"]["sweep"]["n_seeds"] = 2
        cfg["experiments"]["generalization"]["eval_episodes"] = 20
    if args.seeds is not None:
        cfg["seeds"] = list(range(args.seed_offset, args.seed_offset + args.seeds))
    if args.episodes is not None:
        for ex in cfg["experiments"].values():
            if "episodes" in ex:
                ex["episodes"] = args.episodes
    for algo in cfg["hparams"]:
        if args.alpha is not None:
            cfg["hparams"][algo]["alpha"] = args.alpha
        if args.gamma is not None:
            cfg["hparams"][algo]["gamma"] = args.gamma
    if args.window is not None:
        cfg["rolling_window"] = args.window
    if args.plots_dir is not None:
        cfg["plots_dir"] = args.plots_dir
    if not 25 <= cfg["rolling_window"] <= 50:
        print(f"[warn] rolling_window={cfg['rolling_window']} is outside the 25-50 range of the brief")
    cfg["experiments"]["sweep"]["n_seeds"] = min(cfg["experiments"]["sweep"]["n_seeds"], len(cfg["seeds"]))
    return cfg


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    return obj


def print_summary(name: str, summary: Dict[str, Any], indent: int = 2) -> None:
    pad = " " * indent
    for k, v in summary.items():
        if isinstance(v, dict) and any(isinstance(x, dict) for x in v.values()):
            print(f"{pad}{k}:")
            print_summary(name, v, indent + 2)
        elif isinstance(v, dict):
            print(f"{pad}{k}:")
            for kk, vv in v.items():
                vv = f"{vv:.3f}" if isinstance(vv, float) else vv
                print(f"{pad}    {kk:45s} {vv}")
        else:
            print(f"{pad}{k}: {v}")


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description="Labyrinth Escape: Tabular Q-Learning vs SARSA")
    parser.add_argument("--experiments", nargs="+", default=["all"], choices=["all", *EXPERIMENTS],
                        help="which experiments to run (default: all)")
    parser.add_argument("--seeds", type=int, default=None, help="number of seeds (uses seed_offset..)")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=None, help="override episodes of every experiment")
    parser.add_argument("--alpha", type=float, default=None, help="learning rate for both algorithms")
    parser.add_argument("--gamma", type=float, default=None, help="discount factor for both algorithms")
    parser.add_argument("--window", type=int, default=None, help="rolling-average window (25-50)")
    parser.add_argument("--plots-dir", type=str, default=None)
    parser.add_argument("--config", type=str, default=None, help="JSON file deep-merged into CONFIG")
    parser.add_argument("--quick", action="store_true", help="few seeds / episodes smoke test")
    args = parser.parse_args(argv)

    cfg = build_config(args)
    out = cfg["plots_dir"]
    os.makedirs(out, exist_ok=True)
    selected = list(EXPERIMENTS) if "all" in args.experiments else list(dict.fromkeys(args.experiments))

    print(f"Seeds: {cfg['seeds']} | window={cfg['rolling_window']} | max_steps={cfg['max_steps']}")
    print(f"Hyper-parameters: {json.dumps(cfg['hparams'])}")
    t0 = time.time()
    summary: Dict[str, Any] = {"config": cfg}
    for name in selected:
        print(f"\n=== Experiment: {name} ===")
        summary[name] = EXPERIMENTS[name](cfg, out)
        print_summary(name, summary[name])

    path = os.path.join(out, "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(summary), f, indent=2)
    print(f"\nSaved {path}. Total time {time.time() - t0:.1f}s")
    return summary


if __name__ == "__main__":
    main()
