"""Visualisation and analysis utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import NUM_ROUTES, ROUTES

DEST_LABELS = [r["dest"] for r in ROUTES]
MARKET_COLORS = {
    "domestic": "#1f77b4",
    "transborder": "#ff7f0e",
    "international": "#2ca02c",
}


def smooth(values: list[float], window: int = 100) -> np.ndarray:
    """Simple moving average."""
    arr = np.array(values)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def plot_training_curve(
    rewards: list[float],
    title: str = "Training Reward Curve",
    window: int = 100,
) -> go.Figure:
    """Plot raw + smoothed episode rewards."""
    smoothed = smooth(rewards, window)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=rewards, mode="lines", name="Raw", opacity=0.3,
        line=dict(color="steelblue"),
    ))
    fig.add_trace(go.Scatter(
        y=smoothed.tolist(),
        x=list(range(window - 1, len(rewards))),
        mode="lines", name=f"SMA-{window}",
        line=dict(color="darkblue", width=2),
    ))
    fig.update_layout(
        title=title, xaxis_title="Episode", yaxis_title="Cumulative Reward",
        template="plotly_white", height=450,
    )
    return fig


def plot_frequency_comparison(
    allocations: dict[str, np.ndarray],
    title: str = "Frequency Allocation Comparison",
) -> go.Figure:
    """Grouped bar chart comparing allocations from different strategies."""
    fig = go.Figure()
    for name, freqs in allocations.items():
        fig.add_trace(go.Bar(
            x=DEST_LABELS, y=freqs.tolist(), name=name,
        ))
    fig.update_layout(
        title=title, xaxis_title="Destination", yaxis_title="Daily Flights",
        barmode="group", template="plotly_white", height=500,
    )
    return fig


def plot_profit_comparison(
    results: dict[str, dict],
    title: str = "Profit Performance Comparison",
) -> go.Figure:
    """Bar chart with error bars for mean monthly profit by strategy."""
    names = list(results.keys())
    means = [results[n]["mean_profit"] for n in names]
    stds = [results[n]["std_profit"] for n in names]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=names, y=means,
        error_y=dict(type="data", array=stds, visible=True),
        marker_color=["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A"][
            : len(names)
        ],
    ))
    fig.update_layout(
        title=title,
        yaxis_title="Mean Monthly Profit (CAD)",
        template="plotly_white",
        height=450,
    )
    return fig


def build_route_summary_df() -> pd.DataFrame:
    """Create a DataFrame describing the route network."""
    df = pd.DataFrame(ROUTES)
    df["expected_revenue"] = df["base_demand"] * df["base_fare"]
    df.rename(columns={"dest": "Destination", "distance_km": "Distance (km)",
                        "market": "Market", "base_demand": "Base Demand",
                        "base_fare": "Base Fare (CAD)"}, inplace=True)
    return df


def plot_route_network_map(freqs: np.ndarray | None = None) -> go.Figure:
    """Scatter-geo plot of the YYZ route network.

    Bubble size = frequency allocation (if provided) or base demand.
    """
    coords = {
        "YYZ": (43.68, -79.63), "YVR": (49.19, -123.18), "YUL": (45.47, -73.74),
        "YOW": (45.32, -75.67), "YWG": (49.91, -97.24), "YEG": (53.31, -113.58),
        "YYC": (51.13, -114.01), "JFK": (40.64, -73.78), "ORD": (41.97, -87.91),
        "LAX": (33.94, -118.41), "MIA": (25.79, -80.29), "LHR": (51.47, -0.46),
        "CDG": (49.01, 2.55), "FRA": (50.03, 8.57), "CUN": (21.04, -86.87),
        "NRT": (35.76, 140.39),
    }

    fig = go.Figure()

    # Lines from YYZ to each destination
    for i, r in enumerate(ROUTES):
        dest = r["dest"]
        lat0, lon0 = coords["YYZ"]
        lat1, lon1 = coords[dest]
        fig.add_trace(go.Scattergeo(
            lat=[lat0, lat1], lon=[lon0, lon1],
            mode="lines",
            line=dict(width=1, color="gray"),
            showlegend=False,
        ))

    # Destination bubbles
    sizes = freqs if freqs is not None else np.array([r["base_demand"] / 50 for r in ROUTES])
    for i, r in enumerate(ROUTES):
        dest = r["dest"]
        lat, lon = coords[dest]
        fig.add_trace(go.Scattergeo(
            lat=[lat], lon=[lon],
            text=f"{dest}<br>Freq: {int(sizes[i]) if freqs is not None else r['base_demand']} pax",
            mode="markers+text",
            textposition="top center",
            marker=dict(
                size=max(float(sizes[i]) * 3, 6) if freqs is not None else r["base_demand"] / 30,
                color=MARKET_COLORS[r["market"]],
            ),
            name=r["market"],
            showlegend=False,
        ))

    # YYZ hub
    fig.add_trace(go.Scattergeo(
        lat=[43.68], lon=[-79.63], text=["YYZ (Hub)"],
        mode="markers+text", textposition="bottom center",
        marker=dict(size=14, color="red", symbol="star"),
        showlegend=False,
    ))

    fig.update_layout(
        title="YYZ Route Network",
        geo=dict(
            projection_type="natural earth",
            showland=True, landcolor="rgb(243,243,243)",
            showcountries=True, countrycolor="rgb(204,204,204)",
            center=dict(lat=45, lon=-50),
            projection_scale=2.5,
        ),
        template="plotly_white",
        height=550,
    )
    return fig
