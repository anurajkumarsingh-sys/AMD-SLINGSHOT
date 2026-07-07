"""
detector.py — Grid-Guard AMD Edge Engine
Sector V, Kolkata · O(n log n) Isolation Forest · Multi-core n_jobs=-1
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# ── Sector V, Kolkata Bounding Box ──────────────────────────────────────────
LAT_MIN, LAT_MAX = 22.565, 22.580
LON_MIN, LON_MAX = 88.425, 88.440


def get_electricity_data(n: int = 200) -> pd.DataFrame:
    """
    Generate n-point electricity telemetry anchored to Sector V.
    Baseline: 10 + 5·sin(2π·hour/24) kW + Gaussian noise.
    Anomaly injection: positive spikes (+20–50 kW) in ~1% of rows.
    """
    rng = np.random.default_rng(42)
    times = pd.date_range(end=pd.Timestamp.now(), periods=n, freq="min")
    hours = times.hour.to_numpy()

    baseline = 10 + 5 * np.sin(2 * np.pi * hours / 24)
    values   = baseline + rng.normal(0, 0.8, n)

    n_anomalies = max(1, int(n * 0.01))
    anom_idx = rng.choice(n, size=n_anomalies, replace=False)
    values[anom_idx] += rng.uniform(20, 50, n_anomalies)

    return pd.DataFrame({
        "time"  : times,
        "value" : values.round(4),
        "hour"  : hours,
        "lat"   : rng.uniform(LAT_MIN, LAT_MAX, n),
        "lon"   : rng.uniform(LON_MIN, LON_MAX, n),
    })


def get_water_data(n: int = 200) -> pd.DataFrame:
    """
    Generate n-point water-pressure telemetry anchored to Sector V.
    Baseline: 60 + 10·cos(2π·hour/24) PSI + Gaussian noise.
    Anomaly injection: negative drops (−30–40 PSI) in ~1% of rows.
    """
    rng = np.random.default_rng(7)
    times = pd.date_range(end=pd.Timestamp.now(), periods=n, freq="min")
    hours = times.hour.to_numpy()

    baseline = 60 + 10 * np.cos(2 * np.pi * hours / 24)
    values   = baseline + rng.normal(0, 1.2, n)

    n_anomalies = max(1, int(n * 0.01))
    anom_idx = rng.choice(n, size=n_anomalies, replace=False)
    values[anom_idx] -= rng.uniform(30, 40, n_anomalies)

    return pd.DataFrame({
        "time"  : times,
        "value" : values.round(4),
        "hour"  : hours,
        "lat"   : rng.uniform(LAT_MIN, LAT_MAX, n),
        "lon"   : rng.uniform(LON_MIN, LON_MAX, n),
    })


def generate_live_point(utility_type: str, last_time: pd.Timestamp) -> pd.DataFrame:
    """
    Generate exactly ONE new telemetry row 1-minute after last_time.
    3% spontaneous anomaly probability for edge-stream realism.
    Returns a single-row DataFrame compatible with the existing schema.
    """
    rng = np.random.default_rng()          # non-seeded for true randomness
    new_time   = last_time + pd.Timedelta(minutes=1)
    is_anomaly = rng.random() < 0.03       # 3% chance

    if utility_type == "electricity":
        val = 10 + 5 * np.sin(2 * np.pi * new_time.hour / 24) + rng.normal(0, 0.8)
        if is_anomaly:
            val += rng.uniform(20, 50)
    else:  # water
        val = 60 + 10 * np.cos(2 * np.pi * new_time.hour / 24) + rng.normal(0, 1.2)
        if is_anomaly:
            val -= rng.uniform(30, 40)

    return pd.DataFrame({
        "time"  : [new_time],
        "value" : [round(float(val), 4)],
        "hour"  : [new_time.hour],
        "lat"   : [float(rng.uniform(LAT_MIN, LAT_MAX))],
        "lon"   : [float(rng.uniform(LON_MIN, LON_MAX))],
    })


def run_detection(df: pd.DataFrame, contamination: float = 0.02) -> pd.DataFrame:
    """
    Run IsolationForest on the 'value' column.
    n_jobs=-1 saturates all available AMD Ryzen cores for O(n log n) throughput.

    Adds columns:
      anomaly    : -1 (anomaly) | 1 (normal)
      score      : raw anomaly score (lower = more anomalous)
      map_color  : hex color string for st.map
      map_size   : marker size for st.map
    """
    df = df.copy()
    X   = df[["value"]].values
    clf = IsolationForest(
        contamination=contamination,
        n_jobs=-1,           # ← multi-core AMD edge execution
        random_state=42,
    )
    df["anomaly"] = clf.fit_predict(X)
    df["score"]   = clf.score_samples(X)

    # Digital-twin map visual encoding
    df["map_color"] = df["anomaly"].map({-1: "#ff2d55", 1: "#00f0ff"})
    df["map_size"]  = df["anomaly"].map({-1: 250,       1: 20})

    return df


def calculate_degradation_trend(df: pd.DataFrame, utility_type: str) -> pd.Series:
    """
    Rolling-average health signal with utility-specific drift.
    Electricity: slight upward drift (rising load / degradation).
    Water:       slight downward drift (pipe wear / pressure loss).
    Returns a named Series aligned with df.index.
    """
    n           = len(df)
    rolling_avg = df["value"].rolling(window=20, min_periods=1).mean()

    if utility_type == "electricity":
        drift = np.linspace(0, 0.01 * n, n)
    else:
        drift = np.linspace(0, -0.01 * n, n)

    return (rolling_avg + drift).rename("health_trend")
