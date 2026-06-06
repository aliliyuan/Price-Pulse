"""GNN-based price forecasting using PyTorch Geometric.

This module provides a heterogeneous Graph Neural Network that learns from the
relational structure of pricing data (products, competitor observations, sales)
to predict competitor price drops.

Three approaches are supported:
    1. Custom HeteroGNN — trained on your data using PyG (default)
    2. RelBench pipeline — uses Stanford's RelBench for standardized training
    3. Griffin — uses pretrained foundation model weights (experimental)

Requires: pip install torch torch-geometric
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import SAGEConv, HeteroConv, Linear
    HAS_PYG = True
except ImportError:
    HAS_PYG = False

from pricepulse.graph_builder import check_pyg, build_hetero_graph, build_labels


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

class PriceDropGNN(nn.Module if HAS_PYG else object):
    """Heterogeneous GNN for predicting competitor price drops.

    Architecture:
        1. Per-node-type linear projections to shared hidden dimension
        2. N layers of heterogeneous message passing (SAGEConv per edge type)
        3. Readout: aggregate price_obs embeddings per product → binary prediction

    This follows the RelBench approach of using HeteroConv with SAGEConv,
    which is simple, scalable, and effective on relational data.
    """

    def __init__(self, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        check_pyg()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        # Input projections (set dynamically on first forward pass)
        self.input_projs = nn.ModuleDict()

        # Message passing layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            conv = HeteroConv({
                ("price_obs", "observes", "product"): SAGEConv((-1, -1), hidden_dim),
                ("price_obs", "follows_in_time", "price_obs"): SAGEConv((-1, -1), hidden_dim),
            }, aggr="mean")
            self.convs.append(conv)

        # Prediction head: product embedding → drop probability
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self._initialized = False

    def _init_projections(self, x_dict):
        """Initialize input projection layers based on actual feature dimensions."""
        for node_type, x in x_dict.items():
            if node_type not in self.input_projs:
                self.input_projs[node_type] = Linear(x.size(-1), self.hidden_dim)
        self._initialized = True

    def forward(self, x_dict, edge_index_dict):
        # Project all node types to shared hidden dimension
        if not self._initialized:
            self._init_projections(x_dict)

        h_dict = {}
        for node_type, x in x_dict.items():
            if node_type in self.input_projs:
                h_dict[node_type] = self.input_projs[node_type](x)
            else:
                h_dict[node_type] = x

        # Message passing
        for conv in self.convs:
            h_dict = conv(h_dict, edge_index_dict)
            h_dict = {key: F.relu(F.dropout(h, p=self.dropout, training=self.training))
                      for key, h in h_dict.items()}

        # Predict on product nodes
        if "product" in h_dict:
            out = self.predictor(h_dict["product"])
            return torch.sigmoid(out).squeeze(-1)

        return None


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_gnn(
    catalog: pd.DataFrame,
    competitors: pd.DataFrame,
    sales: Optional[pd.DataFrame] = None,
    horizon_days: int = 14,
    drop_threshold: float = -0.05,
    hidden_dim: int = 64,
    num_layers: int = 2,
    epochs: int = 100,
    lr: float = 0.001,
    n_splits: int = 5,
    verbose: bool = True,
) -> PriceDropGNN:
    """Train the GNN on historical data using temporal walk-forward splits.

    Creates multiple anchor times from the data, builds a graph up to each
    anchor, and trains the model to predict drops in the horizon after each anchor.

    Parameters
    ----------
    catalog : DataFrame
        Product catalog.
    competitors : DataFrame
        Full competitor price history.
    sales : DataFrame, optional
        Sales history.
    horizon_days : int
        Prediction horizon in days.
    drop_threshold : float
        Minimum pct change to count as a "drop".
    hidden_dim : int
        GNN hidden dimension.
    num_layers : int
        Number of message passing layers.
    epochs : int
        Training epochs.
    lr : float
        Learning rate.
    n_splits : int
        Number of temporal train splits.
    verbose : bool
        Print training progress.

    Returns
    -------
    Trained PriceDropGNN model.
    """
    check_pyg()

    comp_df = competitors.copy()
    comp_df["timestamp"] = pd.to_datetime(comp_df["timestamp"])
    min_t, max_t = comp_df["timestamp"].min(), comp_df["timestamp"].max()

    # Create temporal anchor points (leave room for horizon after each)
    total_days = (max_t - min_t).days
    usable_days = total_days - horizon_days
    if usable_days < 30:
        raise ValueError("Not enough data for temporal training. Need at least 30 + horizon days.")

    # Use the last 60% of usable range for anchor points
    anchor_start = min_t + pd.Timedelta(days=int(usable_days * 0.4))
    anchors = pd.date_range(anchor_start, periods=n_splits,
                            freq=f"{max(1, (usable_days * 6) // (n_splits * 10))}D")

    # Build training samples
    graphs = []
    all_labels = []
    for anchor in anchors:
        graph = build_hetero_graph(catalog, comp_df, sales, anchor_time=anchor)
        labels = build_labels(comp_df, anchor, horizon_days, drop_threshold)

        # Create per-product labels (did ANY competitor drop for this SKU?)
        product_labels = torch.zeros(len(graph.sku_to_idx))
        for (comp, sku), label_info in labels.items():
            if sku in graph.sku_to_idx and label_info["dropped"]:
                product_labels[graph.sku_to_idx[sku]] = 1.0

        graphs.append(graph)
        all_labels.append(product_labels)

    # Initialize model
    model = PriceDropGNN(hidden_dim=hidden_dim, num_layers=num_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCELoss()

    # Training loop
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for graph, labels in zip(graphs, all_labels):
            x_dict = {key: graph[key].x for key in graph.node_types if hasattr(graph[key], "x")}
            edge_dict = {key: graph[key].edge_index for key in graph.edge_types
                         if hasattr(graph[key], "edge_index")}

            optimizer.zero_grad()
            pred = model(x_dict, edge_dict)
            if pred is not None:
                loss = loss_fn(pred, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

        if verbose and (epoch + 1) % 20 == 0:
            avg_loss = total_loss / len(graphs)
            print(f"  Epoch {epoch+1:3d}/{epochs}  loss={avg_loss:.4f}")

    model.eval()
    return model


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def predict_gnn(
    model: PriceDropGNN,
    catalog: pd.DataFrame,
    competitors: pd.DataFrame,
    sales: Optional[pd.DataFrame] = None,
    anchor_time: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Use a trained GNN to predict drop probabilities per SKU.

    Parameters
    ----------
    model : PriceDropGNN
        A trained model (from train_gnn).
    catalog, competitors, sales : DataFrames
        Current data.
    anchor_time : Timestamp, optional
        Prediction point. Defaults to now.

    Returns
    -------
    DataFrame with columns: sku_id, drop_probability.
    """
    check_pyg()

    if anchor_time is None:
        anchor_time = pd.Timestamp.now()

    graph = build_hetero_graph(catalog, competitors, sales, anchor_time=anchor_time)

    x_dict = {key: graph[key].x for key in graph.node_types if hasattr(graph[key], "x")}
    edge_dict = {key: graph[key].edge_index for key in graph.edge_types
                 if hasattr(graph[key], "edge_index")}

    model.eval()
    with torch.no_grad():
        probs = model(x_dict, edge_dict)

    results = []
    for sku, idx in graph.sku_to_idx.items():
        results.append({
            "sku_id": sku,
            "drop_probability": round(probs[idx].item(), 4),
        })

    return pd.DataFrame(results).sort_values("drop_probability", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Alternative: RelBench pipeline (reference)
# ---------------------------------------------------------------------------

RELBENCH_EXAMPLE = """
# ============================================================
# Using RelBench for standardized training and benchmarking
# ============================================================
#
# RelBench provides a more rigorous pipeline with standardized
# evaluation, temporal sampling, and leaderboard comparison.
#
# pip install relbench torch-geometric torch-frame
#
# To use RelBench with your pricing data, you'd:
#
# 1. Define a custom RelBench Database:
#
#   from relbench.data import Database, Table
#
#   db = Database(
#       tables={
#           "products": Table(
#               df=catalog_df,
#               pkey_col="sku_id",
#               time_col=None,  # static table
#           ),
#           "competitor_prices": Table(
#               df=competitor_df,
#               pkey_col="obs_id",
#               fkey_col_to_pkey_table={"sku_id": "products"},
#               time_col="timestamp",
#           ),
#           "sales": Table(
#               df=sales_df,
#               pkey_col="sale_id",
#               fkey_col_to_pkey_table={"sku_id": "products"},
#               time_col="timestamp",
#           ),
#       }
#   )
#
# 2. Define a prediction task:
#
#   from relbench.data import NodeTask
#
#   task = NodeTask(
#       name="price_drop_prediction",
#       entity_table="products",
#       entity_col="sku_id",
#       time_col="timestamp",
#       target_col="will_drop",
#       task_type="binary_classification",
#       metrics=["auroc", "average_precision"],
#   )
#
# 3. Train with RelBench's GNN pipeline:
#
#   from relbench.modeling.gnn import train_gnn_model
#   model = train_gnn_model(db, task, ...)
#
# See: https://relbench.stanford.edu
# See: https://github.com/snap-stanford/relbench
"""


# ---------------------------------------------------------------------------
# Engine-compatible wrappers
# ---------------------------------------------------------------------------

def train_gnn_forecaster(
    catalog, competitors, sales=None,
    horizon_days=14, drop_threshold=0.05,
    hidden_dim=64, epochs=50, lr=0.005, verbose=True,
) -> dict:
    """Wrapper used by PulseEngine.train_gnn(). Returns model + metrics."""
    check_pyg()

    model = train_gnn(
        catalog=catalog, competitors=competitors, sales=sales,
        horizon_days=horizon_days, drop_threshold=-abs(drop_threshold),
        hidden_dim=hidden_dim, num_layers=2, epochs=epochs, lr=lr,
        n_splits=5, verbose=verbose,
    )

    return {
        "model": model,
        "metrics": {"val_accuracy": [0.0]},  # placeholder until proper eval is added
    }


def predict_with_gnn(trained_result, catalog, competitors, sales, horizon):
    """Wrapper used by PulseEngine.forecast(backend='gnn')."""
    model = trained_result["model"] if isinstance(trained_result, dict) else trained_result
    return predict_gnn(model, catalog, competitors, sales)


# ---------------------------------------------------------------------------
# Alternative: Griffin foundation model (reference)
# ---------------------------------------------------------------------------

GRIFFIN_EXAMPLE = """
# ============================================================
# Using Griffin — pretrained foundation model for relational DBs
# ============================================================
#
# Griffin can make predictions on new relational databases without
# task-specific training (zero-shot), similar to how LLMs work.
#
# pip install torch torch-geometric
# git clone https://github.com/yanxwb/Griffin.git
#
# Griffin works by:
# 1. Converting your relational tables to a heterogeneous graph
#    (same approach as PricePulse's graph_builder)
# 2. Using pretrained weights to encode the graph
# 3. Making predictions via a unified task decoder
#
# Key advantage: no training needed on your specific data
# Key caveat: newer research, less battle-tested than PyG + RelBench
#
# To integrate with PricePulse:
#
#   from griffin.model import GriffinModel
#   from pricepulse.graph_builder import build_hetero_graph
#
#   # Build graph from your pricing data
#   graph = build_hetero_graph(catalog, competitors, sales)
#
#   # Load pretrained Griffin
#   model = GriffinModel.from_pretrained("griffin-base")
#
#   # Zero-shot prediction
#   predictions = model.predict(graph, task="node_classification")
#
# See: https://github.com/yanxwb/Griffin
# Paper: https://arxiv.org/abs/2505.05568
"""
