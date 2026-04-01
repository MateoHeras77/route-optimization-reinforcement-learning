"""RL agents: factored Q-Learning and Stable-Baselines3 PPO wrapper."""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import trange

from src.config import NUM_ROUTES, QLearningConfig


# ── Factored Q-Learning (per-route Q-tables) ────────────────────────────
class QLearningAgent:
    """Factored Q-Learning agent with independent Q-tables per route.

    Instead of a single monolithic Q-table over the full joint action space
    (3^15 ≈ 14.3M), we maintain one Q-table per route with 3 actions each
    (decrease / keep / increase). The shared reward is distributed to each
    route's Q-update, enabling tractable learning.

    State discretisation:
        Each route sees a local state: [own_freq_norm, own_demand_ratio]
        discretised into ``n_bins`` buckets per dimension.
    """

    def __init__(self, config: QLearningConfig | None = None, n_bins: int = 8):
        self.cfg = config or QLearningConfig()
        self.n_bins = n_bins
        self.epsilon = self.cfg.epsilon_start

        # One Q-table per route: state_tuple → np.array(3)
        self.q_tables: list[dict[tuple, np.ndarray]] = [
            defaultdict(lambda: np.zeros(3)) for _ in range(NUM_ROUTES)
        ]
        self._bins = np.linspace(0, 1, n_bins + 1)[1:-1]

    def _local_state(self, obs: np.ndarray, route_idx: int) -> tuple:
        """Extract and discretise the local state for a single route."""
        freq_norm = obs[route_idx]
        demand_ratio = obs[NUM_ROUTES + route_idx]
        return (
            int(np.digitize(freq_norm, self._bins)),
            int(np.digitize(demand_ratio, self._bins)),
        )

    def select_action(self, obs: np.ndarray, explore: bool = True) -> np.ndarray:
        actions = np.empty(NUM_ROUTES, dtype=int)
        for i in range(NUM_ROUTES):
            state = self._local_state(obs, i)
            if explore and np.random.random() < self.epsilon:
                actions[i] = np.random.randint(0, 3)
            else:
                actions[i] = int(np.argmax(self.q_tables[i][state]))
        return actions

    def update(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> float:
        total_td = 0.0
        for i in range(NUM_ROUTES):
            state = self._local_state(obs, i)
            next_state = self._local_state(next_obs, i)
            a = int(action[i])

            best_next = 0.0 if done else float(np.max(self.q_tables[i][next_state]))
            td_target = reward / NUM_ROUTES + self.cfg.gamma * best_next
            td_error = td_target - self.q_tables[i][state][a]
            self.q_tables[i][state][a] += self.cfg.alpha * td_error
            total_td += abs(td_error)

        self.epsilon = max(
            self.cfg.epsilon_end, self.epsilon * self.cfg.epsilon_decay
        )
        return total_td / NUM_ROUTES

    def save(self, path: str | Path) -> None:
        data = [dict(qt) for qt in self.q_tables]
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load(self, path: str | Path) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_tables = [
            defaultdict(lambda: np.zeros(3), d) for d in data
        ]


def train_q_learning(
    env,
    config: QLearningConfig | None = None,
    seed: int = 42,
) -> tuple[QLearningAgent, list[float]]:
    """Train factored Q-Learning agent and return (agent, episode_rewards)."""
    cfg = config or QLearningConfig()
    agent = QLearningAgent(cfg)
    episode_rewards: list[float] = []

    for ep in trange(cfg.num_episodes, desc="Q-Learning"):
        obs, _ = env.reset(seed=seed + ep)
        total_reward = 0.0
        for _ in range(cfg.max_steps):
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.update(obs, action, reward, next_obs, terminated or truncated)
            obs = next_obs
            total_reward += reward
            if terminated or truncated:
                break
        episode_rewards.append(total_reward)

    return agent, episode_rewards


# ── PPO via Stable-Baselines3 ──────────────────────────────────────────
def train_ppo(
    env,
    total_timesteps: int = 200_000,
    seed: int = 42,
    verbose: int = 1,
):
    """Train a PPO agent and return (model, training_log).

    Returns a stable_baselines3.PPO model.
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    class RewardLogger(BaseCallback):
        """Collect episode rewards during training."""

        def __init__(self):
            super().__init__()
            self.episode_rewards: list[float] = []

        def _on_step(self) -> bool:
            infos = self.locals.get("infos", [])
            for info in infos:
                if "episode" in info:
                    self.episode_rewards.append(info["episode"]["r"])
            return True

    callback = RewardLogger()
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=verbose,
        seed=seed,
    )
    model.learn(total_timesteps=total_timesteps, callback=callback)
    return model, callback.episode_rewards
