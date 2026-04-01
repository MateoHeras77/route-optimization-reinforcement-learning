"""Baseline allocation strategies for comparison with RL agents."""

import numpy as np

from src.config import (
    MAX_DAILY_FREQ,
    MIN_DAILY_FREQ,
    NUM_ROUTES,
    ROUTES,
    TOTAL_AIRCRAFT,
    TOTAL_DAILY_SLOTS,
)


def greedy_proportional_allocation() -> np.ndarray:
    """Allocate frequency proportional to base demand, respecting constraints.

    This is the main heuristic baseline: routes with higher base demand
    receive more flights.
    """
    demands = np.array([r["base_demand"] for r in ROUTES], dtype=np.float64)
    total_demand = demands.sum()

    budget = min(TOTAL_DAILY_SLOTS, TOTAL_AIRCRAFT)
    raw = (demands / total_demand) * budget
    freqs = np.clip(np.round(raw), MIN_DAILY_FREQ, MAX_DAILY_FREQ).astype(int)

    # Adjust to not exceed budget
    while freqs.sum() > budget:
        idx = np.argmax(freqs)
        freqs[idx] -= 1
    while freqs.sum() < budget and freqs.max() < MAX_DAILY_FREQ:
        idx = np.argmax(demands / (freqs + 1))  # best marginal demand
        freqs[idx] += 1

    return freqs.astype(np.float64)


def revenue_weighted_allocation() -> np.ndarray:
    """Allocate proportional to expected revenue (demand * fare)."""
    rev_scores = np.array(
        [r["base_demand"] * r["base_fare"] for r in ROUTES], dtype=np.float64
    )
    total = rev_scores.sum()

    budget = min(TOTAL_DAILY_SLOTS, TOTAL_AIRCRAFT)
    raw = (rev_scores / total) * budget
    freqs = np.clip(np.round(raw), MIN_DAILY_FREQ, MAX_DAILY_FREQ).astype(int)

    while freqs.sum() > budget:
        idx = np.argmin(rev_scores / freqs)
        freqs[idx] = max(freqs[idx] - 1, MIN_DAILY_FREQ)
    while freqs.sum() < budget and freqs.max() < MAX_DAILY_FREQ:
        idx = np.argmax(rev_scores / (freqs + 1))
        freqs[idx] += 1

    return freqs.astype(np.float64)


def uniform_allocation() -> np.ndarray:
    """Equal frequency across all routes (naive baseline)."""
    budget = min(TOTAL_DAILY_SLOTS, TOTAL_AIRCRAFT)
    per_route = max(budget // NUM_ROUTES, MIN_DAILY_FREQ)
    freqs = np.full(NUM_ROUTES, per_route, dtype=np.float64)
    freqs = np.clip(freqs, MIN_DAILY_FREQ, MAX_DAILY_FREQ)
    return freqs


def evaluate_static_policy(
    env, freqs: np.ndarray, n_episodes: int = 50, seed: int = 0
) -> dict:
    """Run a fixed allocation through the environment and collect metrics."""
    from src.config import NUM_ROUTES

    episode_profits = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        total_profit = 0.0
        for _ in range(env.episode_length):
            # Action = "keep current" for all routes (delta = 0 → action = 1)
            # But first force frequencies to the desired static allocation
            env._freqs = freqs.copy()
            env._apply_constraints()
            action = np.ones(NUM_ROUTES, dtype=int)  # keep
            obs, reward, terminated, truncated, info = env.step(action)
            total_profit += info["daily_profit"]
            if terminated or truncated:
                break
        episode_profits.append(total_profit)

    return {
        "mean_profit": float(np.mean(episode_profits)),
        "std_profit": float(np.std(episode_profits)),
        "min_profit": float(np.min(episode_profits)),
        "max_profit": float(np.max(episode_profits)),
        "episodes": n_episodes,
    }
