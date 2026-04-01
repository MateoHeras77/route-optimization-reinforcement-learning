"""Custom Gymnasium environment for YYZ route-frequency optimisation."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.config import (
    MAX_DAILY_FREQ,
    MIN_DAILY_FREQ,
    NUM_ROUTES,
    ROUTES,
    TOTAL_AIRCRAFT,
    TOTAL_DAILY_SLOTS,
)
from src.demand import compute_cost, compute_demand, compute_revenue


class RouteNetworkEnv(gym.Env):
    """Gym environment where the agent adjusts daily flight frequencies.

    **State** (2 * NUM_ROUTES):
        [current_freq_0 … current_freq_N, demand_level_0 … demand_level_N]
        Frequencies are normalised to [0, 1] and demand levels are relative
        to base demand.

    **Action** (Discrete, 3^NUM_ROUTES flattened *or* MultiDiscrete):
        For each route: 0 = decrease freq, 1 = keep, 2 = increase.

    **Reward**:
        Daily network profit = sum(revenue - cost) across all routes,
        scaled to a manageable magnitude.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        episode_length: int = 30,
        seed: int | None = None,
        stochastic: bool = True,
    ):
        super().__init__()
        self.episode_length = episode_length
        self.stochastic = stochastic
        self.rng = np.random.default_rng(seed)

        # Action: one of {-1, 0, +1} per route  →  MultiDiscrete
        self.action_space = spaces.MultiDiscrete([3] * NUM_ROUTES, seed=seed)

        # Observation: freq (normalised) + demand ratio per route
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(2 * NUM_ROUTES,), dtype=np.float32
        )

        self._freqs: np.ndarray | None = None
        self._step: int = 0
        self._day_of_year: int = 0

    # ── helpers ──────────────────────────────────────────────────────
    def _normalise_freq(self) -> np.ndarray:
        return (self._freqs - MIN_DAILY_FREQ) / max(
            MAX_DAILY_FREQ - MIN_DAILY_FREQ, 1
        )

    def _demand_ratios(self) -> np.ndarray:
        """Current demand / base demand for each route (clipped to [0,1])."""
        ratios = np.array(
            [
                compute_demand(
                    i,
                    int(self._freqs[i]),
                    day_of_year=self._day_of_year,
                    day_of_week=self._step % 7,
                    rng=self.rng,
                )
                / max(ROUTES[i]["base_demand"], 1)
                for i in range(NUM_ROUTES)
            ],
            dtype=np.float32,
        )
        return np.clip(ratios, 0.0, 1.0)

    def _get_obs(self) -> np.ndarray:
        return np.concatenate(
            [self._normalise_freq(), self._demand_ratios()]
        ).astype(np.float32)

    def _apply_constraints(self) -> None:
        """Enforce slot, fleet, and per-route bounds."""
        self._freqs = np.clip(self._freqs, MIN_DAILY_FREQ, MAX_DAILY_FREQ)

        # Total slot limit
        while self._freqs.sum() > TOTAL_DAILY_SLOTS:
            excess = np.where(self._freqs > MIN_DAILY_FREQ)[0]
            if len(excess) == 0:
                break
            idx = self.rng.choice(excess)
            self._freqs[idx] -= 1

        # Fleet limit (each flight uses 1 aircraft, simplification)
        while self._freqs.sum() > TOTAL_AIRCRAFT:
            excess = np.where(self._freqs > MIN_DAILY_FREQ)[0]
            if len(excess) == 0:
                break
            idx = self.rng.choice(excess)
            self._freqs[idx] -= 1

    # ── Gym API ──────────────────────────────────────────────────────
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Start with a balanced allocation
        avg = max(TOTAL_AIRCRAFT // NUM_ROUTES, MIN_DAILY_FREQ)
        self._freqs = np.full(NUM_ROUTES, avg, dtype=np.float64)
        self._apply_constraints()

        self._step = 0
        self._day_of_year = self.rng.integers(1, 366)
        return self._get_obs(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        deltas = action.astype(np.float64) - 1  # map {0,1,2} → {-1,0,+1}
        self._freqs += deltas
        self._apply_constraints()

        # Compute daily profit
        daily_profit = 0.0
        route_details: list[dict] = []
        for i in range(NUM_ROUTES):
            freq = int(self._freqs[i])
            pax = compute_demand(
                i,
                freq,
                day_of_year=self._day_of_year + self._step,
                day_of_week=self._step % 7,
                rng=self.rng if self.stochastic else np.random.default_rng(42),
            )
            rev = compute_revenue(pax, i)
            cost = compute_cost(i, freq)
            profit = rev - cost
            daily_profit += profit
            route_details.append(
                {"route": ROUTES[i]["dest"], "freq": freq, "pax": pax,
                 "revenue": rev, "cost": cost, "profit": profit}
            )

        # Scale reward for stable learning (profit is in thousands)
        reward = float(daily_profit / 100_000)

        self._step += 1
        terminated = self._step >= self.episode_length
        truncated = False

        info = {
            "daily_profit": daily_profit,
            "total_flights": int(self._freqs.sum()),
            "route_details": route_details,
        }
        return self._get_obs(), reward, terminated, truncated, info

    def get_frequencies(self) -> np.ndarray:
        """Return current frequency allocation (copy)."""
        return self._freqs.copy()
