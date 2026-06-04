"""Competitor behavior profiling: patterns, rhythms, leader/follower dynamics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def profile_competitors(changes: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Build a behavior profile for each competitor.

    Analyzes:
    - Change frequency and magnitude
    - Drop vs raise ratio
    - Day-of-week patterns
    - Leader/follower relationships between competitors
    """
    competitors = raw["competitor"].unique()
    profiles = []

    for comp in competitors:
        comp_df = changes[changes["competitor"] == comp]
        actual_changes = comp_df[comp_df["is_change"] == True]

        if len(actual_changes) < 2:
            profiles.append(_empty_profile(comp))
            continue

        # --- Basic stats ---
        time_diffs = actual_changes["timestamp"].diff().dt.total_seconds() / 86400
        change_freq = time_diffs.median() if len(time_diffs.dropna()) > 0 else float("nan")

        avg_mag = actual_changes["pct_change"].abs().mean()
        drops = actual_changes[actual_changes["pct_change"] < 0]
        drop_rate = len(drops) / len(actual_changes) if len(actual_changes) > 0 else 0

        # --- Day-of-week pattern ---
        dow_counts = actual_changes["day_of_week"].value_counts()
        peak_day = dow_counts.index[0] if len(dow_counts) > 0 else float("nan")

        profiles.append({
            "competitor": comp,
            "total_changes": len(actual_changes),
            "change_frequency": round(change_freq, 1),
            "avg_magnitude": round(avg_mag, 4),
            "drop_rate": round(drop_rate, 3),
            "peak_day": int(peak_day) if pd.notna(peak_day) else None,
            "follows": None,
            "follow_rate": None,
            "avg_follow_lag_days": None,
        })

    profiles_df = pd.DataFrame(profiles)

    # --- Leader/follower detection ---
    profiles_df = _detect_followers(profiles_df, changes, competitors)

    return profiles_df


def _detect_followers(
    profiles: pd.DataFrame,
    changes: pd.DataFrame,
    competitors: list,
    max_lag_days: int = 7,
) -> pd.DataFrame:
    """Detect if competitor B tends to follow competitor A's price moves.

    For each pair (A, B) on each shared SKU, check if B's drops follow A's
    drops within `max_lag_days`. The pair with the highest follow rate wins.
    """
    if len(competitors) < 2:
        return profiles

    # Get drop events per competitor per SKU
    drops = changes[(changes["is_change"] == True) & (changes["pct_change"] < -0.005)].copy()
    if len(drops) < 4:
        return profiles

    pair_stats = []
    for leader in competitors:
        for follower in competitors:
            if leader == follower:
                continue

            leader_drops = drops[drops["competitor"] == leader]
            follower_drops = drops[drops["competitor"] == follower]

            shared_skus = set(leader_drops["sku_id"]) & set(follower_drops["sku_id"])
            if not shared_skus:
                continue

            follows = 0
            total = 0
            lags = []

            for sku in shared_skus:
                l_times = leader_drops[leader_drops["sku_id"] == sku]["timestamp"].values
                f_times = follower_drops[follower_drops["sku_id"] == sku]["timestamp"].values

                for lt in l_times:
                    total += 1
                    diffs = (f_times - lt) / np.timedelta64(1, "D")
                    valid = diffs[(diffs > 0) & (diffs <= max_lag_days)]
                    if len(valid) > 0:
                        follows += 1
                        lags.append(float(valid.min()))

            if total >= 3:
                pair_stats.append({
                    "leader": leader,
                    "follower": follower,
                    "follow_rate": follows / total,
                    "avg_lag": np.mean(lags) if lags else float("nan"),
                    "sample_size": total,
                })

    if not pair_stats:
        return profiles

    pairs_df = pd.DataFrame(pair_stats)

    # For each follower, pick the leader with the highest follow rate
    for follower in competitors:
        fdata = pairs_df[pairs_df["follower"] == follower]
        if len(fdata) == 0:
            continue
        best = fdata.loc[fdata["follow_rate"].idxmax()]
        if best["follow_rate"] >= 0.3:  # only report if meaningful
            mask = profiles["competitor"] == follower
            profiles.loc[mask, "follows"] = best["leader"]
            profiles.loc[mask, "follow_rate"] = round(best["follow_rate"], 3)
            profiles.loc[mask, "avg_follow_lag_days"] = round(best["avg_lag"], 1)

    return profiles


def _empty_profile(comp: str) -> dict:
    return {
        "competitor": comp,
        "total_changes": 0,
        "change_frequency": float("nan"),
        "avg_magnitude": float("nan"),
        "drop_rate": float("nan"),
        "peak_day": None,
        "follows": None,
        "follow_rate": None,
        "avg_follow_lag_days": None,
    }
