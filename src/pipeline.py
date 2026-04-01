"""End-to-end training and evaluation pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.agents import train_ppo, train_q_learning
from src.baselines import (
    evaluate_static_policy,
    greedy_proportional_allocation,
    revenue_weighted_allocation,
    uniform_allocation,
)
from src.config import QLearningConfig
from src.environment import RouteNetworkEnv


RESULTS_DIR = Path(__file__).resolve().parent.parent / "data"


def run_baselines(env: RouteNetworkEnv, n_episodes: int = 50) -> dict:
    """Evaluate all baseline strategies and return results dict."""
    baselines = {
        "Uniform": uniform_allocation(),
        "Greedy (Demand)": greedy_proportional_allocation(),
        "Revenue-Weighted": revenue_weighted_allocation(),
    }
    results = {}
    for name, freqs in baselines.items():
        res = evaluate_static_policy(env, freqs, n_episodes=n_episodes)
        res["frequencies"] = freqs.tolist()
        results[name] = res
        print(f"{name:>20s}: profit = {res['mean_profit']:>12,.0f} +/- {res['std_profit']:>10,.0f}")
    return results


def run_q_learning(
    env: RouteNetworkEnv,
    config: QLearningConfig | None = None,
    n_eval: int = 50,
) -> dict:
    """Train Q-Learning agent, evaluate, and return results."""
    cfg = config or QLearningConfig()
    agent, rewards = train_q_learning(env, cfg)

    # Evaluate learned policy
    episode_profits = []
    learned_freqs = None
    for ep in range(n_eval):
        obs, _ = env.reset(seed=1000 + ep)
        total_profit = 0.0
        for _ in range(env.episode_length):
            action = agent.select_action(obs, explore=False)
            obs, reward, terminated, truncated, info = env.step(action)
            total_profit += info["daily_profit"]
            if terminated or truncated:
                break
        episode_profits.append(total_profit)
        if learned_freqs is None:
            learned_freqs = env.get_frequencies()

    return {
        "mean_profit": float(np.mean(episode_profits)),
        "std_profit": float(np.std(episode_profits)),
        "min_profit": float(np.min(episode_profits)),
        "max_profit": float(np.max(episode_profits)),
        "episodes": n_eval,
        "training_rewards": rewards,
        "frequencies": learned_freqs.tolist() if learned_freqs is not None else [],
        "agent": agent,
    }


def run_ppo(
    env: RouteNetworkEnv,
    total_timesteps: int = 200_000,
    n_eval: int = 50,
) -> dict:
    """Train PPO agent, evaluate, and return results."""
    model, train_rewards = train_ppo(env, total_timesteps=total_timesteps)

    episode_profits = []
    learned_freqs = None
    for ep in range(n_eval):
        obs, _ = env.reset(seed=2000 + ep)
        total_profit = 0.0
        for _ in range(env.episode_length):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_profit += info["daily_profit"]
            if terminated or truncated:
                break
        episode_profits.append(total_profit)
        if learned_freqs is None:
            learned_freqs = env.get_frequencies()

    return {
        "mean_profit": float(np.mean(episode_profits)),
        "std_profit": float(np.std(episode_profits)),
        "min_profit": float(np.min(episode_profits)),
        "max_profit": float(np.max(episode_profits)),
        "episodes": n_eval,
        "training_rewards": train_rewards,
        "frequencies": learned_freqs.tolist() if learned_freqs is not None else [],
        "model": model,
    }


def main() -> None:
    """Full pipeline: baselines → Q-Learning → PPO → save results."""
    RESULTS_DIR.mkdir(exist_ok=True)
    env = RouteNetworkEnv(episode_length=30, seed=42)

    print("=" * 60)
    print("  Route Network Optimization — Training Pipeline")
    print("=" * 60)

    # 1. Baselines
    print("\n── Baselines ──")
    baseline_results = run_baselines(env)

    # 2. Q-Learning
    print("\n── Q-Learning ──")
    ql_results = run_q_learning(env)
    print(f"  Q-Learning: profit = {ql_results['mean_profit']:>12,.0f} +/- {ql_results['std_profit']:>10,.0f}")

    # 3. PPO
    print("\n── PPO ──")
    ppo_results = run_ppo(env)
    print(f"  PPO:        profit = {ppo_results['mean_profit']:>12,.0f} +/- {ppo_results['std_profit']:>10,.0f}")

    # 4. Save summary
    summary = {
        "baselines": {k: {kk: vv for kk, vv in v.items()} for k, v in baseline_results.items()},
        "q_learning": {k: v for k, v in ql_results.items() if k not in ("agent", "training_rewards")},
        "ppo": {k: v for k, v in ppo_results.items() if k not in ("model", "training_rewards")},
    }
    with open(RESULTS_DIR / "results_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nResults saved to {RESULTS_DIR / 'results_summary.json'}")
    print("Done.")


if __name__ == "__main__":
    main()
