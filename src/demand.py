"""Demand simulation model with seasonality, day-of-week effects, and price elasticity."""

import numpy as np

from src.config import (
    AIRCRAFT_CAPACITY,
    DOW_EFFECT,
    PRICE_ELASTICITY,
    ROUTES,
    SEASONALITY_AMPLITUDE,
)


def seasonal_factor(day_of_year: int) -> float:
    """Sinusoidal seasonality peaking in summer (day ~180)."""
    return 1.0 + SEASONALITY_AMPLITUDE * np.sin(
        2 * np.pi * (day_of_year - 80) / 365
    )


def dow_factor(day_of_week: int) -> float:
    """Day-of-week demand multiplier (0=Mon … 6=Sun)."""
    return DOW_EFFECT.get(day_of_week, 1.0)


def compute_demand(
    route_idx: int,
    frequency: int,
    day_of_year: int = 180,
    day_of_week: int = 2,
    fare_ratio: float = 1.0,
    rng: np.random.Generator | None = None,
) -> int:
    """Return realised passenger demand for a single route on a given day.

    Parameters
    ----------
    route_idx : int
        Index into ``ROUTES``.
    frequency : int
        Number of departures scheduled for this route today.
    day_of_year : int
        Calendar day (1-365) used for seasonality.
    day_of_week : int
        0=Monday … 6=Sunday.
    fare_ratio : float
        Ratio of offered fare to base fare (1.0 = base).
    rng : np.random.Generator, optional
        Random number generator for stochastic noise.
    """
    if rng is None:
        rng = np.random.default_rng()

    route = ROUTES[route_idx]
    base = route["base_demand"]

    # Apply multiplicative factors
    demand = base * seasonal_factor(day_of_year) * dow_factor(day_of_week)

    # Price elasticity: demand shifts when fare differs from base
    demand *= fare_ratio ** PRICE_ELASTICITY

    # Stochastic noise (truncated normal, CV ≈ 10 %)
    noise = rng.normal(1.0, 0.10)
    demand *= max(noise, 0.5)

    # Cap at total seat capacity offered
    max_seats = frequency * AIRCRAFT_CAPACITY
    return int(min(round(demand), max_seats))


def compute_revenue(pax: int, route_idx: int, fare_ratio: float = 1.0) -> float:
    """Revenue = pax * fare."""
    return pax * ROUTES[route_idx]["base_fare"] * fare_ratio


def compute_cost(route_idx: int, frequency: int) -> float:
    """Total operating cost for *frequency* flights on a route."""
    from src.config import COST_PER_KM, FIXED_COST_PER_FLIGHT

    route = ROUTES[route_idx]
    variable = COST_PER_KM * route["distance_km"] * AIRCRAFT_CAPACITY * frequency
    fixed = FIXED_COST_PER_FLIGHT * frequency
    return variable + fixed
