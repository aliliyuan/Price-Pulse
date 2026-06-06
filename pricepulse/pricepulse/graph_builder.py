"""Convert relational pricing tables into a PyTorch Geometric heterogeneous temporal graph.

This follows the RelBench approach: each table becomes a node type, each row a node,
and foreign key relationships become edges. Temporal information is preserved so the
GNN only sees data before the prediction time (no leakage).

Requires: pip install torch torch-geometric torch-frame
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

try:
    import torch
    from torch_geometric.data import HeteroData
    HAS_PYG = True
except ImportError:
    HAS_PYG = False


def check_pyg():
    if not HAS_PYG:
        raise ImportError(
            "GNN features require PyTorch Geometric. Install with:\n"
            "  pip install torch torch-geometric torch-frame\n"
            "See: https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html"
        )


def build_hetero_graph(
    catalog: pd.DataFrame,
    competitors: pd.DataFrame,
    sales: Optional[pd.DataFrame] = None,
    anchor_time: Optional[pd.Timestamp] = None,
) -> "HeteroData":
    """Build a heterogeneous temporal graph from pricing tables.

    Graph structure:
        Node types:
            - 'product': one node per SKU (features: price, cost)
            - 'price_obs': one node per competitor price observation
            - 'sale': one node per sales record (optional)

        Edge types:
            - ('price_obs', 'observes', 'product'): price observations → products
            - ('price_obs', 'follows_in_time', 'price_obs'): temporal chain per competitor+SKU
            - ('sale', 'sold', 'product'): sales → products (optional)

    Parameters
    ----------
    catalog : DataFrame
        Columns: sku_id, name, price, cost, category.
    competitors : DataFrame
        Columns: sku_id, competitor, price, timestamp.
    sales : DataFrame, optional
        Columns: sku_id, quantity, price, timestamp.
    anchor_time : Timestamp, optional
        Only include data before this time (for backtesting without leakage).
    """
    check_pyg()

    data = HeteroData()

    # --- Filter by anchor time ---
    comp_df = competitors.copy()
    comp_df["timestamp"] = pd.to_datetime(comp_df["timestamp"])
    if anchor_time is not None:
        comp_df = comp_df[comp_df["timestamp"] < anchor_time]

    sales_df = None
    if sales is not None:
        sales_df = sales.copy()
        sales_df["timestamp"] = pd.to_datetime(sales_df["timestamp"])
        if anchor_time is not None:
            sales_df = sales_df[sales_df["timestamp"] < anchor_time]

    # --- Product nodes ---
    sku_to_idx = {sku: i for i, sku in enumerate(catalog["sku_id"].unique())}

    product_features = []
    for _, row in catalog.iterrows():
        product_features.append([
            row["price"],
            row.get("cost", row["price"] * 0.6),
        ])
    data["product"].x = torch.tensor(product_features, dtype=torch.float)
    data["product"].sku_ids = list(sku_to_idx.keys())

    # --- Price observation nodes ---
    comp_df = comp_df.sort_values(["competitor", "sku_id", "timestamp"]).reset_index(drop=True)
    comp_df["prev_price"] = comp_df.groupby(["competitor", "sku_id"])["price"].shift(1)
    comp_df["pct_change"] = ((comp_df["price"] - comp_df["prev_price"]) / comp_df["prev_price"]).fillna(0)
    comp_df["day_of_week"] = comp_df["timestamp"].dt.dayofweek / 6.0
    comp_df["days_ago"] = (comp_df["timestamp"].max() - comp_df["timestamp"]).dt.days

    comp_names = comp_df["competitor"].unique()
    comp_to_idx = {c: i for i, c in enumerate(comp_names)}
    comp_df["comp_idx"] = comp_df["competitor"].map(comp_to_idx).astype(float)

    price_features = comp_df[["price", "pct_change", "day_of_week", "comp_idx", "days_ago"]].values
    data["price_obs"].x = torch.tensor(price_features, dtype=torch.float)
    data["price_obs"].timestamps = torch.tensor(
        comp_df["timestamp"].values.astype(np.int64) // 10**9, dtype=torch.long
    )

    # --- Edge: price_obs → product ---
    src, dst = [], []
    for i, row in comp_df.iterrows():
        if row["sku_id"] in sku_to_idx:
            src.append(i)
            dst.append(sku_to_idx[row["sku_id"]])
    data["price_obs", "observes", "product"].edge_index = torch.tensor([src, dst], dtype=torch.long)

    # --- Edge: temporal chain per competitor+SKU ---
    t_src, t_dst = [], []
    for _, group in comp_df.groupby(["competitor", "sku_id"]):
        idxs = group.index.tolist()
        for j in range(1, len(idxs)):
            t_src.append(idxs[j - 1])
            t_dst.append(idxs[j])
    if t_src:
        data["price_obs", "follows_in_time", "price_obs"].edge_index = torch.tensor(
            [t_src, t_dst], dtype=torch.long
        )

    # --- Sale nodes + edges ---
    if sales_df is not None and len(sales_df) > 0:
        data["sale"].x = torch.tensor(sales_df[["quantity", "price"]].values, dtype=torch.float)
        s_src, s_dst = [], []
        for i, (_, row) in enumerate(sales_df.iterrows()):
            if row["sku_id"] in sku_to_idx:
                s_src.append(i)
                s_dst.append(sku_to_idx[row["sku_id"]])
        data["sale", "sold", "product"].edge_index = torch.tensor([s_src, s_dst], dtype=torch.long)

    # Metadata
    data.sku_to_idx = sku_to_idx
    data.comp_to_idx = comp_to_idx

    return data


def build_labels(
    competitors: pd.DataFrame,
    anchor_time: pd.Timestamp,
    horizon_days: int = 14,
    drop_threshold: float = -0.05,
) -> dict:
    """Build prediction labels: did competitor drop price within the horizon?

    Uses data AFTER anchor_time to create ground-truth labels for training.

    Returns
    -------
    dict mapping (competitor, sku_id) -> {"dropped": bool, "pct_change": float}
    """
    comp_df = competitors.copy()
    comp_df["timestamp"] = pd.to_datetime(comp_df["timestamp"])

    future_end = anchor_time + pd.Timedelta(days=horizon_days)
    before = comp_df[comp_df["timestamp"] < anchor_time]
    window = comp_df[(comp_df["timestamp"] >= anchor_time) & (comp_df["timestamp"] < future_end)]

    last_prices = before.groupby(["competitor", "sku_id"])["price"].last()
    min_prices = window.groupby(["competitor", "sku_id"])["price"].min()

    labels = {}
    for key in last_prices.index:
        if key in min_prices.index:
            pct = (min_prices[key] - last_prices[key]) / last_prices[key]
            labels[key] = {"dropped": pct < drop_threshold, "pct_change": pct}

    return labels
