#!/usr/bin/env python3
"""PricePulse Demo — generates sample data, runs the full pipeline, and produces
a visual HTML dashboard you can open in any browser.

Usage:
    cd pricepulse
    PYTHONPATH=. python examples/generate_demo.py

Outputs:
    examples/data/catalog.csv
    examples/data/competitor_prices.csv
    examples/data/sales.csv
    examples/demo_report.html   ← open this in your browser
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from pricepulse import PulseEngine

OUTPUT_DIR = Path(__file__).parent / "data"
REPORT_PATH = Path(__file__).parent / "demo_report.html"


# ── Data generation ──────────────────────────────────────────────────────

def generate_data():
    np.random.seed(42)

    skus = [f"SKU-{i}" for i in range(100, 108)]
    names = [
        "Wireless Headphones Pro", "USB-C Hub 7-Port",
        "Mechanical Keyboard TKL", "4K Webcam Ultra",
        "Portable SSD 1TB", "Smart Power Strip",
        "Laptop Stand Aluminum", "Noise Cancelling Earbuds",
    ]
    base_prices = [79.99, 34.99, 129.99, 89.99, 109.99, 29.99, 49.99, 59.99]
    costs = [round(p * np.random.uniform(0.45, 0.60), 2) for p in base_prices]
    categories = ["Audio", "Accessories", "Peripherals", "Video",
                  "Storage", "Power", "Accessories", "Audio"]

    catalog = pd.DataFrame({
        "sku_id": skus, "name": names, "price": base_prices,
        "cost": costs, "category": categories,
    })

    # 180 days of competitor price history
    competitors_list = ["TechDirect", "GadgetZone", "MegaDeals"]
    dates = pd.date_range(end="2026-06-01", periods=180, freq="D")
    rows = []

    for sku, base_price in zip(skus, base_prices):
        for comp in competitors_list:
            offset = np.random.uniform(-0.04, 0.06)
            price = base_price * (1 + offset)

            for i, date in enumerate(dates):
                # TechDirect: frequent small drops, weekly rhythm
                if comp == "TechDirect":
                    if i > 0 and i % 7 == 2 and np.random.random() < 0.35:
                        price *= np.random.uniform(0.94, 0.99)
                    elif i > 0 and np.random.random() < 0.08:
                        price *= np.random.uniform(1.01, 1.04)

                # GadgetZone: follows TechDirect with 2-4 day lag
                elif comp == "GadgetZone":
                    td_rows = [r for r in rows if r["competitor"] == "TechDirect" and r["sku_id"] == sku]
                    if len(td_rows) >= 4:
                        recent = td_rows[-1]["price"]
                        prev = td_rows[-4]["price"]
                        if recent < prev * 0.97 and np.random.random() < 0.72:
                            price = recent * np.random.uniform(0.99, 1.02)

                # MegaDeals: seasonal — drops in clusters
                elif comp == "MegaDeals":
                    month = date.month
                    if month in (3, 6, 9, 11) and np.random.random() < 0.25:
                        price *= np.random.uniform(0.92, 0.97)
                    elif np.random.random() < 0.03:
                        price *= np.random.uniform(1.01, 1.06)

                price *= np.random.uniform(0.998, 1.002)
                price = round(max(price, base_price * 0.6), 2)
                rows.append({"sku_id": sku, "competitor": comp, "price": price, "timestamp": date})

    competitor_prices = pd.DataFrame(rows)

    # Sales history
    sales_rows = []
    for sku, base_price in zip(skus, base_prices):
        base_qty = np.random.randint(5, 25)
        for date in dates:
            dow_factor = 1.3 if date.dayofweek < 5 else 0.7
            qty = max(1, int(base_qty * dow_factor * np.random.uniform(0.6, 1.4)))
            sale_price = base_price * np.random.uniform(0.95, 1.0)
            sales_rows.append({"sku_id": sku, "quantity": qty,
                               "price": round(sale_price, 2), "timestamp": date})

    sales = pd.DataFrame(sales_rows)
    return catalog, competitor_prices, sales


# ── SVG chart helpers ────────────────────────────────────────────────────

def svg_sparkline(values, width=200, height=40, color="#e5a133", show_area=True):
    """Generate a tiny SVG sparkline from a list of values."""
    if not values or len(values) < 2:
        return ""
    mn, mx = min(values), max(values)
    rng = mx - mn if mx != mn else 1
    n = len(values)
    points = []
    for i, v in enumerate(values):
        x = (i / (n - 1)) * width
        y = height - ((v - mn) / rng) * (height - 4) - 2
        points.append(f"{x:.1f},{y:.1f}")
    path = " ".join(points)
    area_points = f"0,{height} " + path + f" {width},{height}"
    area = f'<polygon points="{area_points}" fill="{color}" opacity="0.08"/>' if show_area else ""
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'{area}'
        f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="1.5" stroke-linejoin="round"/>'
        f'</svg>'
    )


def svg_bar(value, max_val=1.0, width=120, height=18, color="#e5a133", label=""):
    """Horizontal bar with value label."""
    bar_w = max(2, (value / max_val) * width) if max_val > 0 else 2
    return (
        f'<svg width="{width + 60}" height="{height}" style="vertical-align:middle">'
        f'<rect x="0" y="2" width="{width}" height="{height-4}" rx="3" fill="#1a1a1e"/>'
        f'<rect x="0" y="2" width="{bar_w:.0f}" height="{height-4}" rx="3" fill="{color}"/>'
        f'<text x="{width+6}" y="{height-4}" font-size="12" fill="#e4e2dc" font-family="monospace">{label}</text>'
        f'</svg>'
    )


# ── HTML report generator ────────────────────────────────────────────────

def generate_report(engine, catalog, competitor_prices):
    profiles = engine.profile_competitors()
    forecast = engine.forecast(horizon=14)
    sim = engine.simulate(
        scenario={"competitor": "TechDirect", "sku_id": "SKU-100", "change_pct": -0.08},
        strategies=["hold", "match", "split", "undercut_3"],
    )

    # ── Profile cards ──
    profile_cards = ""
    for _, row in profiles.iterrows():
        follows_html = ""
        if pd.notna(row.get("follows")) and row["follows"] is not None:
            follows_html = f'''
            <div class="follow-badge">
                ⚡ Follows <strong>{row["follows"]}</strong> —
                {row["follow_rate"]*100:.0f}% of the time, ~{row["avg_follow_lag_days"]:.1f} day lag
            </div>'''

        # Get price history for sparkline
        comp_data = competitor_prices[competitor_prices["competitor"] == row["competitor"]]
        # Average price across SKUs per day
        daily_avg = comp_data.groupby("timestamp")["price"].mean().values[-60:]
        spark = svg_sparkline(list(daily_avg), width=180, height=36)

        profile_cards += f'''
        <div class="card">
            <div class="card-header">
                <h3>{row["competitor"]}</h3>
                <div class="spark">{spark}</div>
            </div>
            <div class="stats-row">
                <div class="stat">
                    <div class="stat-value">{row["total_changes"]}</div>
                    <div class="stat-label">Price changes</div>
                </div>
                <div class="stat">
                    <div class="stat-value">{row["avg_magnitude"]*100:.1f}%</div>
                    <div class="stat-label">Avg move</div>
                </div>
                <div class="stat">
                    <div class="stat-value">{row["drop_rate"]*100:.0f}%</div>
                    <div class="stat-label">Drops</div>
                </div>
                <div class="stat">
                    <div class="stat-value">~{row["change_frequency"]:.0f}d</div>
                    <div class="stat-label">Frequency</div>
                </div>
            </div>
            {follows_html}
        </div>'''

    # ── Forecast table ──
    top_forecast = forecast.nlargest(10, "drop_probability")
    forecast_rows = ""
    for _, row in top_forecast.iterrows():
        color = "#e85c5c" if row["drop_probability"] > 0.6 else "#e5a133" if row["drop_probability"] > 0.3 else "#5bd88a"
        bar = svg_bar(row["drop_probability"], 1.0, 100, 16, color, f'{row["drop_probability"]*100:.0f}%')
        chg_color = "#e85c5c" if row["expected_change_pct"] < -0.02 else "#e4e2dc"
        forecast_rows += f'''
        <tr>
            <td>{row["competitor"]}</td>
            <td><code>{row["sku_id"]}</code></td>
            <td>${row["current_price"]:.2f}</td>
            <td style="color:{chg_color}">{row["expected_change_pct"]*100:+.1f}%</td>
            <td>{bar}</td>
        </tr>'''

    # ── Simulation table ──
    sim_rows = ""
    for _, row in sim.iterrows():
        margin_color = "#5bd88a" if row["margin_impact_pct"] > 0 else "#e85c5c"
        rec_badge = "★" if "Best" in row["recommendation"] else ""
        sim_rows += f'''
        <tr class="{'highlight-row' if rec_badge else ''}">
            <td>{row["label"]}</td>
            <td>${row["your_new_price"]:.2f}</td>
            <td>{row["est_volume_change_pct"]*100:+.1f}%</td>
            <td style="color:{margin_color};font-weight:600">{row["margin_impact_pct"]*100:+.1f}%</td>
            <td>{row["recommendation"]} {rec_badge}</td>
        </tr>'''

    # ── Price history chart (SVG) for a key SKU ──
    sku_chart = _build_sku_chart(competitor_prices, catalog, "SKU-100")

    # ── Assemble HTML ──
    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PricePulse — Demo Report</title>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
:root{{--bg:#0a0a0c;--surface:#131316;--surface2:#1a1a1e;--border:#252529;
--text:#e4e2dc;--text2:#908e87;--text3:#5c5b57;--amber:#e5a133;--green:#5bd88a;--red:#e85c5c;
--mono:'Menlo','Monaco','Courier New',monospace;--sans:system-ui,-apple-system,sans-serif}}
body{{background:var(--bg);color:var(--text);font-family:var(--sans);padding:40px 20px;
-webkit-font-smoothing:antialiased;max-width:960px;margin:0 auto}}
h1{{font-size:28px;font-weight:300;margin-bottom:4px}}
h2{{font-size:18px;font-weight:500;margin:48px 0 16px;color:var(--amber);
letter-spacing:.04em;text-transform:uppercase;font-size:12px}}
h3{{font-size:18px;font-weight:500}}
.subtitle{{color:var(--text2);font-size:14px;margin-bottom:40px}}
.badge{{display:inline-block;font-family:var(--mono);font-size:11px;color:var(--amber);
padding:3px 10px;border:1px solid rgba(229,161,51,.2);border-radius:12px;
background:rgba(229,161,51,.06);margin-bottom:24px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}}
.card{{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:22px;
transition:border-color .2s}}
.card:hover{{border-color:var(--text3)}}
.card-header{{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:16px}}
.stats-row{{display:flex;gap:20px;flex-wrap:wrap}}
.stat-value{{font-size:20px;font-weight:600;font-family:var(--mono)}}
.stat-label{{font-size:11px;color:var(--text3);margin-top:2px;text-transform:uppercase;letter-spacing:.04em}}
.follow-badge{{margin-top:14px;font-size:13px;color:var(--text2);padding:8px 12px;
background:rgba(91,216,138,.06);border:1px solid rgba(91,216,138,.15);border-radius:6px}}
table{{width:100%;border-collapse:collapse;font-size:14px}}
th{{text-align:left;padding:10px 12px;border-bottom:2px solid var(--border);
font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--text3)}}
td{{padding:10px 12px;border-bottom:1px solid var(--border)}}
tr:hover{{background:var(--surface)}}
.highlight-row{{background:rgba(91,216,138,.04)}}
code{{font-family:var(--mono);font-size:13px;color:var(--amber)}}
.chart-container{{background:var(--surface);border:1px solid var(--border);border-radius:10px;
padding:24px;margin:16px 0}}
.chart-title{{font-size:14px;font-weight:500;margin-bottom:16px}}
.chart-legend{{display:flex;gap:20px;margin-top:12px;font-size:12px;color:var(--text2)}}
.chart-legend span{{display:flex;align-items:center;gap:6px}}
.legend-dot{{width:10px;height:10px;border-radius:2px}}
.sim-scenario{{background:var(--surface);border:1px solid var(--border);border-radius:8px;
padding:14px 18px;margin-bottom:16px;font-size:14px;color:var(--text2)}}
.sim-scenario strong{{color:var(--red)}}
footer{{margin-top:60px;padding-top:20px;border-top:1px solid var(--border);
font-size:12px;color:var(--text3);text-align:center}}
</style>
</head>
<body>

<div class="badge">PricePulse v0.1.0 — Demo Report</div>
<h1>Competitive Pricing Intelligence</h1>
<div class="subtitle">8 SKUs · 3 competitors · 180 days of price history · Generated {pd.Timestamp.now().strftime("%B %d, %Y")}</div>

<h2>Competitor Behavior Profiles</h2>
<div class="cards">
{profile_cards}
</div>

<h2>Price History — SKU-100 (Wireless Headphones Pro)</h2>
{sku_chart}

<h2>14-Day Price Drop Forecast</h2>
<table>
<thead><tr><th>Competitor</th><th>SKU</th><th>Current</th><th>Expected Δ</th><th>Drop Probability</th></tr></thead>
<tbody>
{forecast_rows}
</tbody>
</table>

<h2>Response Simulation</h2>
<div class="sim-scenario">
    Scenario: <strong>TechDirect drops SKU-100 by 8%</strong> — what should you do?
</div>
<table>
<thead><tr><th>Strategy</th><th>Your Price</th><th>Volume Δ</th><th>Margin Δ</th><th>Assessment</th></tr></thead>
<tbody>
{sim_rows}
</tbody>
</table>

<footer>
    Generated by <strong>PricePulse</strong> — open-source competitive pricing intelligence<br>
    github.com/yourusername/pricepulse
</footer>

</body>
</html>'''

    return html


def _build_sku_chart(competitor_prices, catalog, sku_id, width=880, height=200):
    """Build an SVG price history chart for a single SKU showing all competitors."""
    colors = {"TechDirect": "#e5a133", "GadgetZone": "#5bd88a", "MegaDeals": "#c4a7e7"}
    sku_data = competitor_prices[competitor_prices["sku_id"] == sku_id].copy()
    sku_data = sku_data.sort_values("timestamp")

    your_price = catalog[catalog["sku_id"] == sku_id]["price"].values[0]

    all_prices = list(sku_data["price"]) + [your_price]
    mn = min(all_prices) * 0.98
    mx = max(all_prices) * 1.02
    rng = mx - mn if mx != mn else 1

    min_t = sku_data["timestamp"].min()
    max_t = sku_data["timestamp"].max()
    t_range = (max_t - min_t).total_seconds() or 1

    pad_left = 50
    pad_right = 20
    pad_top = 10
    pad_bottom = 30
    chart_w = width - pad_left - pad_right
    chart_h = height - pad_top - pad_bottom

    def tx(t):
        return pad_left + ((t - min_t).total_seconds() / t_range) * chart_w

    def ty(p):
        return pad_top + chart_h - ((p - mn) / rng) * chart_h

    # Grid lines and y-axis labels
    grid = ""
    n_ticks = 5
    for i in range(n_ticks + 1):
        p = mn + (rng * i / n_ticks)
        y = ty(p)
        grid += f'<line x1="{pad_left}" y1="{y:.0f}" x2="{width-pad_right}" y2="{y:.0f}" stroke="#252529" stroke-width="0.5"/>'
        grid += f'<text x="{pad_left-6}" y="{y:.0f}" text-anchor="end" font-size="10" fill="#5c5b57" font-family="monospace">${p:.0f}</text>'

    # X-axis month labels
    months_shown = set()
    for _, row in sku_data.iterrows():
        month_key = row["timestamp"].strftime("%Y-%m")
        if month_key not in months_shown:
            months_shown.add(month_key)
            x = tx(row["timestamp"])
            grid += f'<text x="{x:.0f}" y="{height-4}" text-anchor="middle" font-size="10" fill="#5c5b57" font-family="monospace">{row["timestamp"].strftime("%b")}</text>'

    # Your price reference line
    yp_y = ty(your_price)
    grid += f'<line x1="{pad_left}" y1="{yp_y:.0f}" x2="{width-pad_right}" y2="{yp_y:.0f}" stroke="#e4e2dc" stroke-width="1" stroke-dasharray="4,4" opacity="0.3"/>'
    grid += f'<text x="{width-pad_right+4}" y="{yp_y:.0f}" font-size="10" fill="#e4e2dc" opacity="0.5" font-family="monospace">You</text>'

    # Competitor lines
    lines = ""
    legend_items = ""
    for comp in sku_data["competitor"].unique():
        color = colors.get(comp, "#888")
        comp_rows = sku_data[sku_data["competitor"] == comp].sort_values("timestamp")
        points = " ".join([f"{tx(r['timestamp']):.1f},{ty(r['price']):.1f}" for _, r in comp_rows.iterrows()])
        lines += f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.5" opacity="0.85"/>'
        legend_items += f'<span><div class="legend-dot" style="background:{color}"></div>{comp}</span>'

    svg = f'''
    <div class="chart-container">
        <svg width="100%" viewBox="0 0 {width} {height}">
            {grid}
            {lines}
        </svg>
        <div class="chart-legend">
            {legend_items}
            <span><div class="legend-dot" style="background:#e4e2dc;opacity:0.4"></div>Your price</span>
        </div>
    </div>'''
    return svg


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    print("🔵 Generating sample pricing data...")
    catalog, competitor_prices, sales = generate_data()

    # Save CSVs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(OUTPUT_DIR / "catalog.csv", index=False)
    competitor_prices.to_csv(OUTPUT_DIR / "competitor_prices.csv", index=False)
    sales.to_csv(OUTPUT_DIR / "sales.csv", index=False)
    print(f"   ✅ Saved sample data to {OUTPUT_DIR}/")

    print("🔵 Running PricePulse analysis...")
    engine = PulseEngine(catalog=catalog, competitors=competitor_prices, sales=sales)

    print("🔵 Generating HTML report...")
    html = generate_report(engine, catalog, competitor_prices)

    REPORT_PATH.write_text(html, encoding="utf-8")
    print(f"   ✅ Report saved to {REPORT_PATH}")
    print(f"\n   Open in your browser: file://{REPORT_PATH.resolve()}\n")


if __name__ == "__main__":
    main()
