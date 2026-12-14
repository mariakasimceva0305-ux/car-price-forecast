"""Exact calendar target, expanding/fixed training windows and metrics."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from .settings import CAT, CONTROL_END, CONTROL_START, VALIDATION_END, VALIDATION_START


def evaluation_months():
    return pd.period_range(VALIDATION_START, VALIDATION_END, freq="M").append(
        pd.period_range(CONTROL_START, CONTROL_END, freq="M"))


def build_target(data):
    future = data[[*CAT, "month", "median_price", "ads_count"]].rename(
        columns={"median_price": "actual_price", "ads_count": "label_ads"})
    future["month"] -= 2
    merged = data.merge(future, on=[*CAT, "month"], how="inner", validate="one_to_one")
    merged["label_month"] = merged["month"] + 2
    merged["target"] = np.log(merged["actual_price"] / merged["median_price"])
    return merged


def score(frame):
    actual, forecast = frame["actual_price"], frame["forecast_price"]
    current = frame["median_price"]
    error = actual - forecast
    naive_error = actual - current
    return {"n": len(frame), "mae_rub": mean_absolute_error(actual, forecast),
            "r2_price": r2_score(actual, forecast),
            "r2_change": r2_score(actual - current, forecast - current),
            "median_ape": np.median(abs(error) / actual) * 100,
            "mae_vs_carry_rub": np.mean(abs(naive_error)) - np.mean(abs(error))}


def training_window(dataset, month, size):
    known = dataset["label_month"].le(month)
    if size is not None:
        known &= dataset["month"].ge(month - 2 - (size - 1))
    return dataset.loc[known]
