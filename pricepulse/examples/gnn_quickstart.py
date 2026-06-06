#!/usr/bin/env python3
"""PricePulse GNN Quickstart — train a graph neural network on pricing data.

This example shows how to use the GNN forecaster instead of the simple
trend-based forecaster. The GNN learns from the relational structure
of your data (products ↔ competitor prices ↔ sales) to predict price drops.

Requirements:
    pip install torch torch-geometric pricepulse

Usage:
    python examples/gnn_quickstart.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Check dependencies first
try:
    import torch
    from torch_geometric.data import HeteroData
    print(f"✅ PyTorch {torch.__version__}")
    print(f"✅ PyTorch Geometric available")
except ImportError:
    print("❌ This example requires PyTorch and PyTorch Geometric.")
    print()
    print("Install with:")
    print("  pip install torch torch-geometric")
    print()
    print("For detailed install instructions:")
    print("  https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html")
    print()
    print("Meanwhile, run the basic quickstart (no GNN needed):")
    print("  python examples/quickstart.py")
    sys.exit(1)

import pandas as pd

from pricepulse.graph_builder import build_hetero_graph, build_labels
from pricepulse.gnn_forecaster import train_gnn, predict_gnn


def main():
    # Reuse sample data generator from the basic quickstart
    from quickstart import generate_sample_data

    print("\n🔵 Generating sample pricing data...")
    catalog, competitor_prices, sales = generate_sample_data()
    print(f"   {len(catalog)} products, {len(competitor_prices)} price observations")

    # ---------------------------------------------------------------
    # Step 1: Visualize the graph structure
    # ---------------------------------------------------------------
    print("\n🔵 Building heterogeneous temporal graph...")
    graph = build_hetero_graph(catalog, competitor_prices, sales)

    print(f"\n   Graph structure:")
    for node_type in graph.node_types:
        n = graph[node_type].x.size(0)
        d = graph[node_type].x.size(1)
        print(f"   • {node_type}: {n:,} nodes × {d} features")

    for edge_type in graph.edge_types:
        n = graph[edge_type].edge_index.size(1)
        print(f"   • {edge_type}: {n:,} edges")

    # ---------------------------------------------------------------
    # Step 2: Train the GNN
    # ---------------------------------------------------------------
    print("\n🔵 Training GNN with temporal walk-forward splits...")
    print("   (This trains on multiple historical snapshots to learn")
    print("    patterns in competitor pricing behavior)\n")

    model = train_gnn(
        catalog=catalog,
        competitors=competitor_prices,
        sales=sales,
        horizon_days=14,
        drop_threshold=-0.05,
        hidden_dim=64,
        num_layers=2,
        epochs=100,
        lr=0.001,
        n_splits=5,
        verbose=True,
    )

    # ---------------------------------------------------------------
    # Step 3: Predict
    # ---------------------------------------------------------------
    print("\n🔵 Predicting price drops for next 14 days...")
    predictions = predict_gnn(
        model=model,
        catalog=catalog,
        competitors=competitor_prices,
        sales=sales,
    )

    print("\n" + "=" * 50)
    print("  GNN PRICE DROP PREDICTIONS")
    print("=" * 50)
    for _, row in predictions.iterrows():
        bar = "█" * int(row["drop_probability"] * 20)
        print(f"  {row['sku_id']:8s}  {row['drop_probability']*100:5.1f}%  {bar}")

    # ---------------------------------------------------------------
    # Step 4: Compare with simple forecaster
    # ---------------------------------------------------------------
    print("\n🔵 Comparing with simple trend-based forecaster...")
    from pricepulse import PulseEngine

    engine = PulseEngine(catalog=catalog, competitors=competitor_prices, sales=sales)
    simple_forecast = engine.forecast(horizon=14)

    # Aggregate simple forecast to per-SKU drop probability
    simple_by_sku = simple_forecast.groupby("sku_id")["drop_probability"].max().reset_index()

    comparison = predictions.merge(simple_by_sku, on="sku_id", suffixes=("_gnn", "_simple"))

    print("\n" + "=" * 50)
    print("  GNN vs SIMPLE COMPARISON")
    print("=" * 50)
    print(f"  {'SKU':<10} {'GNN':>8} {'Simple':>8}")
    print("  " + "-" * 28)
    for _, row in comparison.iterrows():
        print(f"  {row['sku_id']:<10} {row['drop_probability_gnn']*100:>7.1f}% {row['drop_probability_simple']*100:>7.1f}%")

    print("\n✅ Done!")
    print("\n   The GNN captures relational patterns (leader/follower dynamics,")
    print("   cross-SKU effects) that simple trend analysis misses.")
    print("   With more data and tuning, the gap widens further.")
    print()


if __name__ == "__main__":
    main()
