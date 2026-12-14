"""Compare 12-month, 24-month and expanding-window forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import baseline_predict
from .collect import read_prices
from .evaluation import build_target, evaluation_months, score, training_window
from .features import add_features, profile
from .residual import catboost_adjustment, historical_priors
from .settings import CONTROL_START

WINDOWS = {"expanding": None, "12m": 12, "24m": 24}

def evaluate(dataset):
    origins = evaluation_months()
    priors = {name: historical_priors(dataset, size) for name, size in WINDOWS.items()}
    predictions = []
    windows = []
    cols = ["brand","model","month","label_month","median_price","actual_price","label_ads"]
    for month in origins:
        test = dataset[dataset["month"].eq(month)]
        split = "dev" if month < pd.Period(CONTROL_START) else "final"
        predictions.append(test[cols].assign(window="none", method="carry_price", split=split,
                                              forecast_price=test["median_price"]))
        for name, size in WINDOWS.items():
            train = training_window(dataset, month, size)
            assert train["label_month"].max() <= month
            if size is not None:
                assert train["month"].nunique() == size
            windows.append({"month": month, "window": name, "train_rows": len(train),
                            "first_origin": train["month"].min(), "last_origin": train["month"].max(),
                            "last_label": train["label_month"].max(), "test_rows": len(test)})
            seg = baseline_predict("segment_drift", train, test)
            adj = catboost_adjustment(train, test, priors[name].loc[train.index].to_numpy())
            for method, forecast in [("segment_drift", seg), ("segment_catboost", adj)]:
                assert (np.isfinite(forecast) & (forecast > 0)).all()
                predictions.append(test[cols].assign(window=name, method=method, split=split,
                                                      forecast_price=forecast))
        print(month, "complete", flush=True)
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(windows)


def aggregated(predictions, columns):
    return pd.DataFrame([{**dict(zip(columns, values)), **score(group)}
                         for values, group in predictions.groupby(columns)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = read_prices(args.data_dir / "ml_dataset.csv")
    dataset = build_target(profile(add_features(source)))
    forecast, windows = evaluate(dataset)
    keys = ["brand", "model", "month", "actual_price"]
    check = forecast.pivot(index=keys, columns=["method", "window"], values="forecast_price")
    assert check.notna().all().all()
    summary = aggregated(forecast, ["split", "method", "window"])
    forecast.to_csv(args.output / "predictions.csv", index=False)
    windows.to_csv(args.output / "training_windows.csv", index=False)
    summary.to_csv(args.output / "metrics.csv", index=False)
    aggregated(forecast, ["split", "method", "window", "month"]).to_csv(
        args.output / "monthly.csv", index=False)
    short = summary[["split","method","window","n","mae_rub","mae_vs_carry_rub","r2_price","r2_change"]]
    print(short.sort_values(["split","mae_rub"]).to_string(index=False), flush=True)



if __name__ == "__main__":
    main()
