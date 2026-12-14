"""Naive price references and the statistical segment trend."""

import numpy as np
import pandas as pd

from .features import SEGMENT

def baseline_predict(method, train, test):
    start = test["median_price"].to_numpy()
    if method == "median_train":
        return np.full(len(test), train["actual_price"].median())
    if method == "carry_price":
        return start
    if method == "market_drift":
        movement = train.groupby("month")["target"].median().tail(12).median()
        return start * np.exp(movement)
    if method == "segment_drift":
        by_month = train.groupby(["month", *SEGMENT])["target"].median()
        by_segment = by_month.groupby(level=SEGMENT).agg(["median", "count"])
        drift = by_segment["median"] * by_segment["count"] / (by_segment["count"] + 12)
        keys = pd.MultiIndex.from_frame(test[SEGMENT])
        return start * np.exp(drift.reindex(keys).fillna(0).to_numpy())
    raise ValueError(f"Unknown baseline {method}")
