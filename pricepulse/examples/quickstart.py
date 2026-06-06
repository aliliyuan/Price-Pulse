#!/usr/bin/env python3
"""PricePulse quickstart — run this to see the full pipeline in action.

Usage:
    python examples/quickstart.py

No external data needed — this script generates realistic sample data.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pricepulse import PulseEngine


def generate_sample_data():
    """Generate realistic competitive pricing data for demo purposes."""
    np.random.seed(42)

    # --- Your catalog ---
    skus = [f"SKU-{i}" for i in range(100, 108)]
    names = [
        "Wireless Headphones Pro",
        "USB-C Hub 7-Port",
        "Mechanical Keyboard TKL",
        "4K Webcam Ultra",
        "Portable SSD 1TB",
        "Smart Power Strip",
        "Laptop Stand Aluminum",
        "Noise Cancelling Earbuds",
    ]
    prices = [79.99, 34.99, 129.99, 89.99, 109.99, 29.99, 49.99, 59.99]
    costs = [p * np.random.uniform(0.45, 0.65) for p in prices]

    catalog = pd.DataFrame({
        "sku_id": skus,
        "name": names,
        "price": prices,
        "cost": [round(c, 2) for c in costs],
        "category": ["Audio", "Accessories", "Peripherals", "Video",
                      "Storage", "Power", "Accessories", "Audio"],
    })

    # --- Competitor price history (180 days) ---
    competitors = ["Comp A", "Comp B", "Comp C"]
    dates = pd.date_range(end=pd.Timestamp.now().normalize(), periods=180, freq="D")
    rows = []

    for sku, base_price in zip(skus, prices):
        for comp in competitors:
            # Each competitor starts near your price with some offset
            offset = np.random.uniform(-0.05, 0.08)
            price = base_price * (1 + offset)

            for i, date in enumerate(dates):
                # Comp A: frequent small drops, weekly rhythm
                if comp == "Comp A":
                    if i > 0 and i % 7 == 2 and np.random.random() < 0.35:
                        price *= np.random.uniform(0.94, 0.99)
                    elif i > 0 and np.random.random() < 0.08:
                        price *= np.random.uniform(1.01, 1.04)

                # Comp B: follows Comp A's drops with 2-4 day lag
                elif comp == "Comp B":
                    comp_a_rows = [r for r in rows if r["competitor"] == "Comp A"
                                   and r["sku_id"] == sku]
                    if len(comp_a_rows) >= 4:
                        recent_a = comp_a_rows[-1]["price"]
                        prev_a = comp_a_rows[-4]["price"]
                        if recent_a < prev_a * 0.97 and np.random.random() < 0.72:
                            price = recent_a * np.random.uniform(0.99, 1.02)

                # Comp C: seasonal — drops in clusters, stable otherwise
                elif comp == "Comp C":
                    month = date.month
                    if month in (3, 6, 9, 11) and np.random.random() < 0.25:
                        price *= np.random.uniform(0.92, 0.97)
                    elif np.random.random() < 0.03:
                        price *= np.random.uniform(1.01, 1.06)

                # Add noise
                price *= np.random.uniform(0.998, 1.002)
                price = round(max(price, base_price * 0.6), 2)

                rows.append({
                    "sku_id": sku,
                    "competitor": comp,
                    "price": price,
                    "timestamp": date,
                })

    competitor_prices = pd.DataFrame(rows)

    # --- Your sales history ---
    sales_rows = []
    for sku, base_price in zip(skus, prices):
        base_qty = np.random.randint(5, 25)
        for date in dates:
            # Volume varies with day of week and randomness
            dow_factor = 1.3 if date.dayofweek < 5 else 0.7
            qty = max(1, int(base_qty * dow_factor * np.random.uniform(0.6, 1.4)))
            # Price varies slightly (your own promotions)
            sale_price = base_price * np.random.uniform(0.95, 1.0)
            sales_rows.append({
                "sku_id": sku,
                "quantity": qty,
                "price": round(sale_price, 2),
                "timestamp": date,
            })

    sales = pd.DataFrame(sales_rows)

    return catalog, competitor_prices, sales


def main():
    print("\n🔵 Generating sample data...")
    catalog, competitor_prices, sales = generate_sample_data()
    print(f"   {len(catalog)} products, {len(competitor_prices)} price observations, {len(sales)} sales records")

    print("\n🔵 Initializing PulseEngine...")
    engine = PulseEngine(
        catalog=catalog,
        competitors=competitor_prices,
        sales=sales,
    )

    # --- Competitor profiles ---
    print("\n" + "=" * 60)
    print("  COMPETITOR PROFILES")
    print("=" * 60)
    profiles = engine.profile_competitors()
    for _, row in profiles.iterrows():
        print(f"\n  {row['competitor']}")
        print(f"    Price changes: {row['total_changes']} total, every ~{row['change_frequency']:.1f} days")
        print(f"    Avg move size: {row['avg_magnitude']*100:.1f}%  |  Drops: {row['drop_rate']*100:.0f}% of moves")
        if pd.notna(row.get("follows")) and row["follows"] is not None:
            print(f"    ⚡ Follows {row['follows']} — {row['follow_rate']*100:.0f}% of the time, ~{row['avg_follow_lag_days']:.1f} day lag")

    # --- Forecast ---
    print("\n" + "=" * 60)
    print("  14-DAY PRICE FORECAST")
    print("=" * 60)
    forecast = engine.forecast(horizon=14)
    top_movers = forecast.nlargest(8, "drop_probability")
    for _, row in top_movers.iterrows():
        arrow = "↓" if row["expected_change_pct"] < 0 else "↑"
        print(
            f"  {row['competitor']:8s} | {row['sku_id']:8s} | "
            f"now ${row['current_price']:>7.2f} → ${row['forecast_price']:>7.2f}  "
            f"{arrow} {row['expected_change_pct']*100:+.1f}%  "
            f"(drop prob: {row['drop_probability']*100:.0f}%)"
        )

    # --- Simulation ---
    print("\n" + "=" * 60)
    print("  RESPONSE SIMULATION")
    print(f"  Scenario: Comp A drops SKU-100 by 8%")
    print("=" * 60)
    sim = engine.simulate(
        scenario={"competitor": "Comp A", "sku_id": "SKU-100", "change_pct": -0.08},
        strategies=["hold", "match", "split", "undercut_3"],
    )
    for _, row in sim.iterrows():
        print(
            f"  {row['label']:25s} | "
            f"${row['your_new_price']:>7.2f} | "
            f"volume {row['est_volume_change_pct']*100:+.1f}% | "
            f"margin {row['margin_impact_pct']*100:+.1f}% | "
            f"{row['recommendation']}"
        )

    # --- Full report ---
    print("\n")
    print(engine.report())

    print("\n✅ Done! Explore the engine interactively:")
    print("   >>> from pricepulse import PulseEngine")
    print("   >>> engine = PulseEngine(catalog='...', competitors='...')")
    print("   >>> engine.profile_competitors()")
    print()


if __name__ == "__main__":
    main()
