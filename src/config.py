"""Project-wide configuration constants."""

from dataclasses import dataclass, field

# ── Route network definition (YYZ hub) ──────────────────────────────────
ROUTES: list[dict] = [
    {"id": 0,  "dest": "YVR", "distance_km": 3350, "market": "domestic",      "base_demand": 320, "base_fare": 380},
    {"id": 1,  "dest": "YUL", "distance_km": 505,  "market": "domestic",      "base_demand": 450, "base_fare": 180},
    {"id": 2,  "dest": "YOW", "distance_km": 365,  "market": "domestic",      "base_demand": 380, "base_fare": 150},
    {"id": 3,  "dest": "YWG", "distance_km": 1510, "market": "domestic",      "base_demand": 200, "base_fare": 260},
    {"id": 4,  "dest": "YEG", "distance_km": 2710, "market": "domestic",      "base_demand": 180, "base_fare": 340},
    {"id": 5,  "dest": "YYC", "distance_km": 2690, "market": "domestic",      "base_demand": 250, "base_fare": 330},
    {"id": 6,  "dest": "JFK", "distance_km": 570,  "market": "transborder",   "base_demand": 500, "base_fare": 220},
    {"id": 7,  "dest": "ORD", "distance_km": 700,  "market": "transborder",   "base_demand": 400, "base_fare": 200},
    {"id": 8,  "dest": "LAX", "distance_km": 3500, "market": "transborder",   "base_demand": 350, "base_fare": 400},
    {"id": 9,  "dest": "MIA", "distance_km": 2050, "market": "transborder",   "base_demand": 300, "base_fare": 300},
    {"id": 10, "dest": "LHR", "distance_km": 5720, "market": "international", "base_demand": 280, "base_fare": 650},
    {"id": 11, "dest": "CDG", "distance_km": 5850, "market": "international", "base_demand": 200, "base_fare": 620},
    {"id": 12, "dest": "FRA", "distance_km": 6330, "market": "international", "base_demand": 180, "base_fare": 600},
    {"id": 13, "dest": "CUN", "distance_km": 2750, "market": "international", "base_demand": 350, "base_fare": 350},
    {"id": 14, "dest": "NRT", "distance_km": 10340,"market": "international", "base_demand": 150, "base_fare": 900},
]

NUM_ROUTES = len(ROUTES)

# ── Capacity & operational constraints ──────────────────────────────────
AIRCRAFT_CAPACITY = 180          # seats per flight
TOTAL_DAILY_SLOTS = 120          # max departures per day from YYZ
MIN_DAILY_FREQ = 1               # minimum frequency per route
MAX_DAILY_FREQ = 12              # maximum frequency per route
TOTAL_AIRCRAFT = 45              # fleet size

# ── Cost model (CAD) ───────────────────────────────────────────────────
COST_PER_KM = 0.03               # variable cost per km per seat
FIXED_COST_PER_FLIGHT = 8_000    # crew, handling, fees per departure

# ── Demand model ────────────────────────────────────────────────────────
PRICE_ELASTICITY = -1.2          # demand elasticity to fare changes
SEASONALITY_AMPLITUDE = 0.25     # +/- demand swing by season
DOW_EFFECT = {                   # day-of-week multiplier
    0: 1.10, 1: 1.05, 2: 1.00,
    3: 1.00, 4: 1.15, 5: 0.80, 6: 0.90,
}

# ── RL hyper-parameters ────────────────────────────────────────────────
@dataclass
class QLearningConfig:
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.9995
    num_episodes: int = 5_000
    max_steps: int = 30           # days in a month

@dataclass
class PPOConfig:
    total_timesteps: int = 200_000
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
