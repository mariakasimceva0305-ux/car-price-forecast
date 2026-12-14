"""Cutoff features for tabular and segment models."""

import numpy as np
import pandas as pd

from .settings import CAT, ROOT

BASE = ["median_vol", "median_mileage", "median_age", "ads_count", "price_mln",
        "is_vol_over_2", "is_vol_over_3", "is_passable_age", "is_old_car"]


MACRO = ["cb_rate", "cny_rate"]


EVENT = ["months_to_law", "is_law_window", "vol_x_law", "heavy_vol_law"]


FEATURES = CAT + BASE + MACRO + EVENT


EVENT_MONTHS = pd.PeriodIndex(["2022-03", "2023-08", "2024-04", "2024-10",
                               "2025-01", "2027-01"], freq="M")


def add_features(frame):
    macro = pd.read_csv(ROOT / "macro.csv")
    macro["month"] = pd.PeriodIndex(macro["month"], freq="M")
    data = frame.merge(macro, on="month", how="left", validate="many_to_one")
    keys = data["month"].astype("int64").to_numpy()
    future = EVENT_MONTHS
    distances = future.astype("int64").to_numpy()[None, :] - keys[:, None]
    data["months_to_law"] = np.where(distances >= 0, distances, 1200).min(axis=1)
    data["months_to_law"] = data["months_to_law"].replace(1200, 12).clip(upper=12)
    data["is_law_window"] = data["months_to_law"].le(2).astype(int)
    data["is_vol_over_2"] = data["median_vol"].gt(2).astype(int)
    data["is_vol_over_3"] = data["median_vol"].gt(3).astype(int)
    data["is_passable_age"] = data["median_age"].between(3, 5).astype(int)
    data["is_old_car"] = data["median_age"].gt(5).astype(int)
    data["vol_x_law"] = data["median_vol"] * data["is_law_window"]
    data["heavy_vol_law"] = data["is_vol_over_2"] * data["is_law_window"]
    data["price_mln"] = data["median_price"] / 1e6
    return data

SEGMENT = ["price_band", "age_band"]


def profile(data):
    data = data.copy()
    data["price_band"] = pd.cut(data["median_price"], [0, 1e6, 2.5e6, np.inf],
                                labels=["low", "middle", "high"]).astype(str)
    data["age_band"] = pd.cut(data["median_age"], [-np.inf, 5, 12, np.inf],
                             labels=["young", "middle", "old"]).astype(str)
    data["log_ads"] = np.log1p(data["ads_count"].clip(lower=0))
    return data
