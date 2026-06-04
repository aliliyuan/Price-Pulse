"""Simulate margin impact of different pricing responses to competitor moves."""

from __future__ import annotations
from typing import Optional

import numpy as np
import pandas as pd


# Default price elasticity of demand (conservative estimate)
DEFAULT_ELASTICITY = -1.5


def simulate_response(
    scenario: dict,
    strategies: list[str],
    catalog: pd.DataFrame,
    sales: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Simulate the margin impact of pricing strategies in response to a competitor move.

    Parameters
    ----------
    scenario : dict
        Must include: competitor, sku_id, change_pct (e.g. -0.08 for 8% drop).
    strategies : list of str
        Options: 'hold', 'match', 'undercut_3', 'undercut_5', 'split'.
    catalog : DataFrame
        Your product catalog.
    sales : DataFrame, optional
        Your sales history (used to estimate base volume and elasticity).
    """
    sku_id = scenario["sku_id"]
    comp_change = scenario["change_pct"]

    product = catalog[catalog["sku_id"] == sku_id]
    if len(product) == 0:
        raise ValueError(f"SKU {sku_id} not found in catalog")
    product = product.iloc[0]

    your_price = product["price"]
    your_cost = product.get("cost", your_price * 0.6)  # assume 40% margin if no cost

    # Estimate base volume from sales data
    if sales is not None and len(sales[sales["sku_id"] == sku_id]) > 0:
        sku_sales = sales[sales["sku_id"] == sku_id]
        days_span = max((sku_sales["timestamp"].max() - sku_sales["timestamp"].min()).days, 1)
        base_daily_volume = sku_sales["quantity"].sum() / days_span
    else:
        base_daily_volume = 10  # default assumption

    # Estimate elasticity (simplified)
    elasticity = _estimate_elasticity(sales, sku_id) if sales is not None else DEFAULT_ELASTICITY

    results = []
    for strategy in strategies:
        new_price, label = _apply_strategy(strategy, your_price, comp_change)
        price_change_pct = (new_price - your_price) / your_price

        # Volume change from own price change (elasticity)
        own_volume_effect = price_change_pct * elasticity

        # Volume change from competitor's move (cross-elasticity, ~0.3x own)
        cross_effect = comp_change * abs(elasticity) * 0.3 if price_change_pct == 0 else 0

        total_volume_change = own_volume_effect + cross_effect
        new_volume = base_daily_volume * (1 + total_volume_change)

        # Margin math
        old_margin_daily = (your_price - your_cost) * base_daily_volume
        new_margin_daily = (new_price - your_cost) * new_volume
        margin_impact = (new_margin_daily - old_margin_daily) / old_margin_daily if old_margin_daily > 0 else 0

        results.append({
            "strategy": strategy,
            "label": label,
            "your_new_price": round(new_price, 2),
            "price_change_pct": round(price_change_pct, 4),
            "est_volume_change_pct": round(total_volume_change, 4),
            "margin_impact_pct": round(margin_impact, 4),
            "est_daily_margin": round(new_margin_daily, 2),
            "recommendation": _recommend(strategy, margin_impact, total_volume_change),
        })

    return pd.DataFrame(results)


def _apply_strategy(strategy: str, price: float, comp_change: float) -> tuple[float, str]:
    """Return (new_price, human_label) for a given strategy."""
    strategies = {
        "hold": (price, "Hold current price"),
        "match": (price * (1 + comp_change), "Match competitor"),
        "undercut_3": (price * (1 + comp_change - 0.03), "Undercut by 3%"),
        "undercut_5": (price * (1 + comp_change - 0.05), "Undercut by 5%"),
        "split": (price * (1 + comp_change / 2), "Split the difference"),
    }
    if strategy not in strategies:
        raise ValueError(f"Unknown strategy: {strategy}. Options: {list(strategies.keys())}")
    return strategies[strategy]


def _estimate_elasticity(sales: Optional[pd.DataFrame], sku_id: str) -> float:
    """Estimate price elasticity from sales history (simplified)."""
    if sales is None:
        return DEFAULT_ELASTICITY

    sku_sales = sales[sales["sku_id"] == sku_id].sort_values("timestamp")
    if len(sku_sales) < 10:
        return DEFAULT_ELASTICITY

    # Simple: correlate price changes with quantity changes
    sku_sales = sku_sales.copy()
    sku_sales["price_pct"] = sku_sales["price"].pct_change()
    sku_sales["qty_pct"] = sku_sales["quantity"].pct_change()
    valid = sku_sales.dropna(subset=["price_pct", "qty_pct"])
    valid = valid[(valid["price_pct"].abs() > 0.001) & (valid["qty_pct"].abs() > 0.001)]

    if len(valid) < 5:
        return DEFAULT_ELASTICITY

    price_var = valid["price_pct"].var()
    if price_var < 1e-10:
        return DEFAULT_ELASTICITY

    elasticity = (valid["qty_pct"] * valid["price_pct"]).mean() / price_var
    return np.clip(elasticity, -5.0, -0.2)


def _recommend(strategy: str, margin_impact: float, volume_change: float) -> str:
    """Generate a simple recommendation label."""
    if margin_impact > 0.02:
        return "★ Best for margin"
    elif margin_impact > -0.01:
        return "Balanced"
    elif volume_change > 0.1:
        return "Volume play"
    else:
        return "Margin risk"
