# PricePulse

**Open-source competitive pricing intelligence.**

Stop reacting to competitor price changes. Start anticipating them.

PricePulse profiles competitor pricing behavior, forecasts likely moves, and simulates your best response — all from your own data. No expensive SaaS, no vendor lock-in.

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

Clone the repo and run the built-in example with sample data:

```bash
git clone https://github.com/yourusername/pricepulse.git
cd pricepulse
pip install -e .
python examples/quickstart.py
```

## How it works

PricePulse uses straightforward, interpretable methods — not a black box:

- **Profiling**: Statistical analysis of price change frequency, magnitude, and timing patterns. Leader/follower detection uses lagged correlation across shared SKUs.
- **Forecasting**: Exponentially weighted trend analysis combined with historical drop frequency (Poisson model for move probability). No deep learning required.
- **Simulation**: Margin math with estimated price elasticity from your sales data, modeling both own-price and cross-price effects.
- **Matching**: Exact UPC/barcode joins where available, fuzzy text similarity (SequenceMatcher) as fallback.

## Roadmap

- [ ] HTML dashboard with interactive charts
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
