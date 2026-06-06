"""PulseEngine — the main entry point for PricePulse."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from pricepulse.matcher import match_products
from pricepulse.profiler import profile_competitors
from pricepulse.forecaster import forecast_moves
from pricepulse.simulator import simulate_response


class PulseEngine:
    """Load pricing data, profile competitors, forecast moves, simulate responses.

    Parameters
    ----------
    catalog : str or DataFrame
        Your product catalog. Required columns: sku_id, name, price.
        Optional: upc, category, cost.
    competitors : str or DataFrame
        Competitor price observations over time.
        Required columns: sku_id, competitor, price, timestamp.
        Optional: upc (for matching).
    sales : str or DataFrame, optional
        Your sales history. Columns: sku_id, quantity, price, timestamp.
    """

    def __init__(
        self,
        catalog: str | pd.DataFrame,
        competitors: str | pd.DataFrame,
        sales: Optional[str | pd.DataFrame] = None,
    ):
        self.catalog = self._load(catalog)
        self.competitors = self._load(competitors)
        self.sales = self._load(sales) if sales is not None else None

        self._validate()
        self._prepare()
        self._gnn_model = None  # trained GNN, populated by train_gnn()

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    @staticmethod
    def _load(src: str | pd.DataFrame) -> pd.DataFrame:
        if isinstance(src, pd.DataFrame):
            return src.copy()
        path = Path(src)
        if path.suffix == ".csv":
            return pd.read_csv(path, parse_dates=["timestamp"] if "timestamp" in pd.read_csv(path, nrows=0).columns else None)
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        raise ValueError(f"Unsupported file format: {path.suffix}")

    def _validate(self):
        for col in ("sku_id", "name", "price"):
            if col not in self.catalog.columns:
                raise ValueError(f"catalog missing required column: {col}")
        for col in ("sku_id", "competitor", "price", "timestamp"):
            if col not in self.competitors.columns:
                raise ValueError(f"competitors missing required column: {col}")
        self.competitors["timestamp"] = pd.to_datetime(self.competitors["timestamp"])
        self.competitors = self.competitors.sort_values("timestamp")
        if self.sales is not None:
            self.sales["timestamp"] = pd.to_datetime(self.sales["timestamp"])

    def _prepare(self):
        """Compute price changes for each competitor-SKU pair."""
        df = self.competitors.copy()
        df = df.sort_values(["competitor", "sku_id", "timestamp"])
        df["prev_price"] = df.groupby(["competitor", "sku_id"])["price"].shift(1)
        df["pct_change"] = (df["price"] - df["prev_price"]) / df["prev_price"]
        df["is_change"] = df["pct_change"].abs() > 0.001
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        self._changes = df

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def match_products(self, method: str = "auto", threshold: float = 0.6) -> pd.DataFrame:
        """Match your catalog SKUs to competitor products.

        Parameters
        ----------
        method : str
            'upc' for exact UPC/barcode match, 'fuzzy' for text similarity,
            'auto' tries UPC first then falls back to fuzzy.
        threshold : float
            Minimum similarity score for fuzzy matching (0-1).

        Returns
        -------
        DataFrame with columns: sku_id, competitor, comp_sku_id, match_score, match_method.
        """
        return match_products(self.catalog, self.competitors, method, threshold)

    def profile_competitors(self) -> pd.DataFrame:
        """Profile each competitor's pricing behavior.

        Returns a DataFrame with one row per competitor containing:
        - change_frequency: avg days between price changes
        - avg_magnitude: average absolute pct change
        - drop_rate: fraction of changes that are decreases
        - peak_day: day of week with most changes (0=Mon)
        - follows: which competitor they tend to follow (if any)
        - follow_rate: how often they follow within the lag window
        - avg_follow_lag_days: average days to follow
        """
        return profile_competitors(self._changes, self.competitors)

    def forecast(
        self,
        horizon: int = 14,
        sku_id: Optional[str] = None,
        backend: str = "simple",
    ) -> pd.DataFrame:
        """Forecast competitor price moves over the next `horizon` days.

        Parameters
        ----------
        horizon : int
            Number of days to forecast.
        sku_id : str, optional
            Filter to a specific SKU. If None, forecasts all SKUs.
        backend : str
            'simple' — trend analysis + historical frequency (default, no dependencies).
            'gnn'   — Graph Neural Network via PyTorch Geometric (requires train_gnn() first).

        Returns
        -------
        DataFrame with columns: sku_id, drop_probability, and method-specific fields.
        """
        if backend == "gnn":
            if self._gnn_model is None:
                raise RuntimeError(
                    "GNN model not trained. Call engine.train_gnn() first, "
                    "or use backend='simple'."
                )
            from pricepulse.gnn_forecaster import predict_with_gnn
            result = predict_with_gnn(
                self._gnn_model, self.catalog, self.competitors,
                self.sales, horizon
            )
            if sku_id is not None:
                result = result[result["sku_id"] == sku_id]
            return result.reset_index(drop=True)

        return forecast_moves(self._changes, self.competitors, horizon, sku_id)

    def train_gnn(
        self,
        horizon_days: int = 14,
        drop_threshold: float = 0.05,
        hidden_dim: int = 64,
        epochs: int = 50,
        lr: float = 0.005,
        verbose: bool = True,
    ) -> dict:
        """Train a GNN model for price-drop forecasting.

        Uses PyTorch Geometric to build a heterogeneous temporal graph from your
        relational data (following the RelBench / Relational Deep Learning approach)
        and trains a GraphSAGE model to predict competitor price drops.

        Requires: pip install torch torch_geometric

        Parameters
        ----------
        horizon_days : int
            Prediction window in days (default 14).
        drop_threshold : float
            Minimum price decrease to count as a "drop" (default 0.05 = 5%).
        hidden_dim : int
            GNN hidden dimension.
        epochs : int
            Training epochs.
        lr : float
            Learning rate.
        verbose : bool
            Print training progress.

        Returns
        -------
        dict with training metrics. The trained model is stored internally
        and used automatically when you call forecast(backend='gnn').

        Example
        -------
        >>> engine.train_gnn(epochs=50, verbose=True)
        >>> predictions = engine.forecast(horizon=14, backend='gnn')
        """
        from pricepulse.gnn_forecaster import train_gnn_forecaster

        result = train_gnn_forecaster(
            catalog=self.catalog,
            competitors=self.competitors,
            sales=self.sales,
            horizon_days=horizon_days,
            drop_threshold=drop_threshold,
            hidden_dim=hidden_dim,
            epochs=epochs,
            lr=lr,
            verbose=verbose,
        )
        self._gnn_model = result

        if verbose:
            final_acc = result["metrics"]["val_accuracy"][-1]
            print(f"\n  ✅ GNN trained — val accuracy: {final_acc:.1%}")
            print(f"  Use engine.forecast(backend='gnn') to generate predictions.\n")

        return result["metrics"]

    def simulate(
        self,
        scenario: dict,
        strategies: list[str] | None = None,
    ) -> pd.DataFrame:
        """Simulate margin impact of different pricing responses.

        Parameters
        ----------
        scenario : dict
            Describes the competitor move, e.g.:
            {"competitor": "Comp A", "sku_id": "SKU-100", "change_pct": -0.08}
        strategies : list of str
            Response strategies to evaluate. Options:
            'hold', 'match', 'undercut_3', 'undercut_5', 'split'.
            Defaults to ['hold', 'match', 'undercut_3'].

        Returns
        -------
        DataFrame with columns: strategy, your_new_price, est_volume_change,
        margin_impact_pct, recommendation.
        """
        if strategies is None:
            strategies = ["hold", "match", "undercut_3"]
        return simulate_response(
            scenario, strategies, self.catalog, self.sales
        )

    def report(self) -> str:
        """Generate a text summary combining profiles, forecasts, and top recommendations."""
        profiles = self.profile_competitors()
        forecasts = self.forecast(horizon=14)

        lines = []
        lines.append("=" * 60)
        lines.append("  PRICEPULSE INTELLIGENCE REPORT")
        lines.append("=" * 60)
        lines.append("")

        lines.append("COMPETITOR PROFILES")
        lines.append("-" * 40)
        for _, row in profiles.iterrows():
            lines.append(f"  {row['competitor']}")
            lines.append(f"    Changes every {row['change_frequency']:.1f} days")
            lines.append(f"    Avg move: {row['avg_magnitude']*100:.1f}%  |  Drops: {row['drop_rate']*100:.0f}% of changes")
            if pd.notna(row.get("follows")):
                lines.append(f"    Follows {row['follows']} ({row['follow_rate']*100:.0f}% of the time, ~{row['avg_follow_lag_days']:.1f}d lag)")
            lines.append("")

        lines.append("14-DAY FORECAST — TOP MOVERS")
        lines.append("-" * 40)
        top = forecasts.nlargest(5, "drop_probability")
        for _, row in top.iterrows():
            lines.append(
                f"  {row['competitor']} / {row['sku_id']}  "
                f"→ {row['drop_probability']*100:.0f}% chance of drop  "
                f"(est. {row['expected_change_pct']*100:+.1f}%)"
            )
        lines.append("")
        lines.append("=" * 60)
        return "\n".join(lines)
