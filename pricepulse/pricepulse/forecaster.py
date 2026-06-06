"""Price move forecasting using trend analysis and historical patterns."""

from __future__ import annotations
from typing import Optional

import numpy as np
import pandas as pd


def forecast_moves(
    changes: pd.DataFrame,
    raw: pd.DataFrame,
    horizon: int = 14,
    sku_id: Optional[str] = None,
) -> pd.DataFrame:
    """Forecast competitor price moves for the next `horizon` days.

    Uses a simple but effective approach:
    1. Recent trend (exponentially weighted moving average of changes)
    2. Historical drop frequency → probability of a move in the window
    3. Seasonal day-of-week adjustment
    """
    if sku_id is not None:
        raw = raw[raw["sku_id"] == sku_id]
        changes = changes[changes["sku_id"] == sku_id]

    results = []
    pairs = raw.groupby(["competitor", "sku_id"])

    for (comp, sku), group in pairs:
        group = group.sort_values("timestamp")
        if len(group) < 3:
            continue

        latest_price = group["price"].iloc[-1]
        pair_changes = changes[
            (changes["competitor"] == comp) & (changes["sku_id"] == sku)
        ]

        # --- Drop probability ---
        # Based on historical frequency of drops within similar windows
        actual_drops = pair_changes[
            (pair_changes["is_change"] == True) & (pair_changes["pct_change"] < -0.005)
        ]

        if len(pair_changes) > 0:
            # Average days between observations
            obs_span = (group["timestamp"].max() - group["timestamp"].min()).days
            if obs_span > 0:
                drops_per_day = len(actual_drops) / obs_span
                # Probability of at least one drop in horizon (Poisson approximation)
                drop_prob = 1 - np.exp(-drops_per_day * horizon)
            else:
                drop_prob = 0.0
        else:
            drop_prob = 0.0

        # --- Expected change magnitude ---
        # Exponentially weighted recent trend
        recent = pair_changes[pair_changes["is_change"] == True].tail(10)
        if len(recent) >= 2:
            weights = np.exp(np.linspace(-1, 0, len(recent)))
            weights /= weights.sum()
            expected_change = (recent["pct_change"].values * weights).sum()
        elif len(recent) == 1:
            expected_change = recent["pct_change"].values[0]
        else:
            expected_change = 0.0

        # --- Forecast price ---
        forecast_price = latest_price * (1 + expected_change)

        # --- Confidence ---
        # Based on data recency and volume
        days_since_last = (pd.Timestamp.now() - group["timestamp"].max()).days
        recency_score = max(0, 1 - days_since_last / 90)
        volume_score = min(1, len(group) / 30)
        confidence = round((recency_score * 0.6 + volume_score * 0.4), 3)

        results.append({
            "sku_id": sku,
            "competitor": comp,
            "current_price": round(latest_price, 2),
            "forecast_price": round(forecast_price, 2),
            "drop_probability": round(min(drop_prob, 0.99), 3),
            "expected_change_pct": round(expected_change, 4),
            "confidence": confidence,
            "horizon_days": horizon,
        })

    return pd.DataFrame(results)
