# PricePulse

**Open-source competitive pricing intelligence.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yourusername/pricepulse/blob/main/examples/demo_notebook.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Stop reacting to competitor price changes. Start anticipating them.

PricePulse profiles competitor pricing behavior, forecasts likely moves, and simulates your best response — all from your own data. No expensive SaaS, no vendor lock-in.

<!-- Add a screenshot of the demo report here for maximum impact:
![PricePulse Demo](docs/demo-screenshot.png)
-->

---

## What it does

- **Competitor profiling** — Detects each competitor's pricing patterns: how often they change, typical magnitude, day-of-week rhythms, and leader/follower dynamics ("Comp B follows Comp A within 3 days, 72% of the time").
- **Move forecasting** — Predicts the probability and direction of competitor price changes over a configurable horizon.
- **Anomaly detection** — Flags unusual price moves that break a competitor's normal pattern.
- **Response simulation** — Models "what if" scenarios: if a competitor drops 8%, what happens to your margin if you hold, match, or undercut?
- **Product matching** — Maps your SKUs to competitor products via UPC/barcode or fuzzy text matching.

## Quickstart

```bash
pip install pricepulse
```

```python
from pricepulse import PulseEngine

engine = PulseEngine(
    catalog="my_products.csv",
    competitors="competitor_prices.csv",
    sales="sales.csv",  # optional
)

# Profile competitor behavior
profiles = engine.profile_competitors()

# Forecast next 14 days
forecast = engine.forecast(horizon=14)

# Simulate your response
sim = engine.simulate(
    scenario={"competitor": "Comp A", "sku_id": "SKU-100", "change_pct": -0.08},
    strategies=["hold", "match", "undercut_3"],
)

# Full text report
print(engine.report())
```

## Data format

**catalog.csv** (your products):

| sku_id | name | price | cost | category |
|--------|------|-------|------|----------|
| SKU-100 | Wireless Headphones Pro | 79.99 | 42.00 | Audio |

**competitor_prices.csv** (price observations over time):

| sku_id | competitor | price | timestamp |
|--------|-----------|-------|-----------|
| SKU-100 | Comp A | 74.99 | 2025-06-01 |

**sales.csv** (optional, improves simulation accuracy):

| sku_id | quantity | price | timestamp |
|--------|----------|-------|-----------|
| SKU-100 | 12 | 79.99 | 2025-06-01 |

## Run the demo

**Option 1: One-click Colab** (no install needed)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yourusername/pricepulse/blob/main/examples/demo_notebook.ipynb)

**Option 2: Visual HTML report**

```bash
git clone https://github.com/yourusername/pricepulse.git
cd pricepulse
PYTHONPATH=. python examples/generate_demo.py
open examples/demo_report.html
```

**Option 3: Terminal quickstart**

```bash
git clone https://github.com/yourusername/pricepulse.git
cd pricepulse
PYTHONPATH=. python examples/quickstart.py
```

Sample data (CSVs) is included in `examples/data/` for reference.

## How it works

PricePulse uses straightforward, interpretable methods — not a black box:

- **Profiling**: Statistical analysis of price change frequency, magnitude, and timing patterns. Leader/follower detection uses lagged correlation across shared SKUs.
- **Forecasting**: Exponentially weighted trend analysis combined with historical drop frequency (Poisson model for move probability). No deep learning required.
- **Simulation**: Margin math with estimated price elasticity from your sales data, modeling both own-price and cross-price effects.
- **Matching**: Exact UPC/barcode joins where available, fuzzy text similarity (SequenceMatcher) as fallback.

## GNN Forecasting (optional)

PricePulse includes an optional Graph Neural Network backend that uses [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) and follows the [Relational Deep Learning](https://relbench.stanford.edu/) approach from Stanford/Kumo.

**Why a GNN?** Traditional ML flattens your relational data into one table, losing the connections between entities. The GNN keeps your data in its natural graph structure — products linked to price observations linked to competitors — and learns patterns across those relationships. This captures cross-entity signals (like leader/follower dynamics) that flat models miss. See [our explanation](docs/graph-explainer.md) for a plain-English walkthrough.

### Install

```bash
pip install pricepulse[gnn]
# or manually:
pip install torch torch_geometric
```

### Usage

```python
from pricepulse import PulseEngine

engine = PulseEngine(
    catalog="my_products.csv",
    competitors="competitor_prices.csv",
    sales="sales.csv",
)

# Train a GNN on your historical data (walk-forward temporal training)
engine.train_gnn(epochs=50, verbose=True)

# Forecast using the trained GNN
gnn_forecast = engine.forecast(horizon=14, backend="gnn")

# Compare with the simple baseline
simple_forecast = engine.forecast(horizon=14, backend="simple")
```

### Run the GNN demo

```bash
python examples/gnn_quickstart.py
```

### How the graph is built

Your relational tables are automatically converted into a heterogeneous temporal graph:

```
products (nodes)  ←──observed_for──  price_obs (nodes)
    ↑                                  │
    └──────────sold──────── sales      └── competitor, price, timestamp
                            (nodes)        day_of_week, pct_change
```

Each table becomes a node type. Foreign keys become edges. Timestamps enable temporal masking so the model never sees future data during training. This follows the same architecture as [RelBench](https://github.com/snap-stanford/relbench) and [Griffin](https://github.com/yanxwb/Griffin).

### Open-source graph models for relational data

PricePulse's GNN backend builds on these open-source projects:

| Project | What it is | Link |
|---------|-----------|------|
| **PyTorch Geometric** | Core GNN library (message passing, graph ops) | [pyg-team/pytorch_geometric](https://github.com/pyg-team/pytorch_geometric) |
| **RelBench** | Benchmark + reference GNN implementation for relational databases (from Jure Leskovec's lab at Stanford) | [snap-stanford/relbench](https://github.com/snap-stanford/relbench) |
| **Griffin** | First open-source foundation model for relational databases (ICML 2025, Peking Univ / Amazon) | [yanxwb/Griffin](https://github.com/yanxwb/Griffin) |
| **PyTorch Frame** | Deep learning on tabular/heterogeneous data (used by RelBench for feature encoding) | [pyg-team/pytorch-frame](https://github.com/pyg-team/pytorch-frame) |

## Roadmap

- [ ] HTML dashboard with interactive charts
- [x] GNN-based forecasting via PyTorch Geometric
- [ ] Griffin foundation model integration
- [ ] Prophet / statsforecast integration for improved forecasting
- [ ] Marketplace API connectors (Amazon, Shopify, BigCommerce)
- [ ] Alerting (email, Slack, webhook)
- [ ] CSV/Excel report export
- [ ] REST API for integration with existing pricing tools

## Contributing

Contributions welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

Areas where help is especially valuable:
- Marketplace scrapers and API connectors
- Improved forecasting models
- Dashboard / visualization
- Real-world testing and feedback

## License

MIT
