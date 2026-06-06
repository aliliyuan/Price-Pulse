"""Product matching: map your SKUs to competitor products."""

from __future__ import annotations
from difflib import SequenceMatcher

import pandas as pd


def match_products(
    catalog: pd.DataFrame,
    competitors: pd.DataFrame,
    method: str = "auto",
    threshold: float = 0.6,
) -> pd.DataFrame:
    """Match catalog SKUs to competitor products.

    Supports UPC/barcode exact matching and fuzzy name matching.
    """
    results = []

    has_upc = "upc" in catalog.columns and "upc" in competitors.columns
    comp_skus = (
        competitors.groupby(["competitor", "sku_id"])
        .agg(name=("sku_id", "first"), **({} if "upc" not in competitors.columns else {"upc": ("upc", "first")}))
        .reset_index()
    )

    # If competitors has a 'name' column, use it for fuzzy matching
    if "name" in competitors.columns:
        comp_skus = competitors.drop_duplicates(["competitor", "sku_id"])[
            ["competitor", "sku_id"] + (["name"] if "name" in competitors.columns else []) + (["upc"] if "upc" in competitors.columns else [])
        ].copy()
        comp_skus = comp_skus.rename(columns={"sku_id": "comp_sku_id", "name": "comp_name"})
    else:
        comp_skus = competitors.drop_duplicates(["competitor", "sku_id"])[
            ["competitor", "sku_id"] + (["upc"] if "upc" in competitors.columns else [])
        ].copy()
        comp_skus = comp_skus.rename(columns={"sku_id": "comp_sku_id"})

    for _, product in catalog.iterrows():
        for _, comp in comp_skus.iterrows():
            score = 0.0
            match_method = None

            # Try UPC first
            if has_upc and method in ("auto", "upc"):
                if pd.notna(product.get("upc")) and pd.notna(comp.get("upc")):
                    if str(product["upc"]) == str(comp["upc"]):
                        score = 1.0
                        match_method = "upc"

            # Fall back to fuzzy name matching
            if match_method is None and method in ("auto", "fuzzy"):
                name_a = str(product.get("name", "")).lower().strip()
                name_b = str(comp.get("comp_name", comp.get("comp_sku_id", ""))).lower().strip()
                if name_a and name_b:
                    score = SequenceMatcher(None, name_a, name_b).ratio()
                    match_method = "fuzzy"

            if score >= threshold:
                results.append({
                    "sku_id": product["sku_id"],
                    "competitor": comp["competitor"],
                    "comp_sku_id": comp["comp_sku_id"],
                    "match_score": round(score, 3),
                    "match_method": match_method,
                })

    df = pd.DataFrame(results)
    if len(df) > 0:
        # Keep best match per sku_id + competitor
        df = df.sort_values("match_score", ascending=False).drop_duplicates(
            ["sku_id", "competitor"], keep="first"
        )
    return df.reset_index(drop=True)
