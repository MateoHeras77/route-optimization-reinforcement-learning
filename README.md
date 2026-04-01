# Route Network Optimization with Reinforcement Learning

Proof-of-concept applying reinforcement learning (Q-Learning and PPO) to optimize flight frequency allocation across a simulated YYZ (Toronto Pearson) hub network.

## Problem Statement

An airline operating a hub at YYZ must decide how many daily flights to schedule on each of 15 routes, given:
- **45 aircraft** and **120 daily departure slots**
- **15 routes** spanning domestic, transborder, and international markets
- **Stochastic demand** with seasonality, day-of-week effects, and price elasticity
- **Operational costs** that scale with distance and frequency

The goal is to **maximize monthly network profit** by learning an adaptive frequency allocation policy.

## Approach

| Strategy | Description |
|---|---|
| **Uniform** | Equal flights per route (naive baseline) |
| **Greedy (Demand)** | Frequency proportional to base demand |
| **Revenue-Weighted** | Frequency proportional to demand × fare |
| **Q-Learning** | Tabular RL with discretised state space |
| **PPO** | Deep RL via Stable-Baselines3 MLP policy |

## Project Structure

```
├── src/
│   ├── config.py        # Network definition, constraints, hyperparameters
│   ├── demand.py        # Demand simulation (seasonality, elasticity, noise)
│   ├── environment.py   # Custom Gymnasium environment
│   ├── agents.py        # Q-Learning and PPO training
│   ├── baselines.py     # Heuristic allocation strategies
│   ├── utils.py         # Visualization utilities (Plotly)
│   └── pipeline.py      # End-to-end training and evaluation
├── notebooks/
│   ├── 01_eda_network.ipynb       # Network exploration & demand analysis
│   └── 02_training_analysis.ipynb # Training, evaluation & business insights
├── data/                # Generated results (JSON)
├── pyproject.toml
└── README.md
```

## Quick Start

```bash
# Create environment and install dependencies
uv venv
source .venv/bin/activate
uv sync

# Run the full training pipeline
uv run python -m src.pipeline

# Or explore interactively via notebooks
uv run jupyter notebook notebooks/
```

## Environment Design

- **State** (30 dims): 15 normalized frequencies + 15 demand ratios
- **Action** (MultiDiscrete): {decrease, keep, increase} per route (3^15 combinations)
- **Reward**: Daily network profit / 100,000 (scaled for stable learning)
- **Episode**: 30 steps (one month of daily allocation decisions)

## Key Technologies

- Python 3.10+
- [Gymnasium](https://gymnasium.farama.org/) — RL environment interface
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) — PPO implementation
- [Plotly](https://plotly.com/python/) — Interactive visualizations
- [NumPy](https://numpy.org/) / [Pandas](https://pandas.pydata.org/) — Data processing

## License

MIT
