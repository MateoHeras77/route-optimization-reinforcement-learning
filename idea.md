# Route Network Optimization with Reinforcement Learning

## Overview

Apply basic reinforcement learning (Q-Learning or stable-baselines PPO) to simulate and optimize frequency allocation across routes in the YYZ network. An RL agent learns to allocate flight frequencies to maximize network revenue while respecting capacity constraints.

## Objective

Demonstrate how RL can outperform simple greedy heuristics in network frequency optimization, providing a proof-of-concept for intelligent route planning.

## Data

All data is **simulated**:

- **Route network environment**: Synthetic set of routes from YYZ with demand curves, cost structures, and capacity constraints.
- **Demand model**: Simulated price-sensitive demand per route that varies by season and day of week.
- **Constraint parameters**: Generated slot limits, aircraft availability, and minimum service requirements.

## Approach

1. Build a custom Gym-compatible environment modeling the YYZ route network.
2. Define state space (current frequency allocation, demand levels), action space (increase/decrease frequency per route), and reward function (revenue minus costs).
3. Implement a greedy baseline that allocates frequency proportional to demand.
4. Train a Q-Learning agent and/or PPO agent using stable-baselines3.
5. Compare RL performance against greedy baseline across multiple demand scenarios.
6. Analyze learned policies and visualize allocation strategies.

## Impact

Showcases the potential of reinforcement learning in airline network planning, a novel and forward-looking application.
