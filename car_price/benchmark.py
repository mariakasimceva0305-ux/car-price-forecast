"""Compare reference models, fitted regressors and ablations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import baseline_predict
from .collect import read_prices
from .estimators import price_predict
from .evaluation import build_target, evaluation_months, score
from .features import EVENT, FEATURES, MACRO, add_features, profile
from .settings import CAT, CONTROL_START, ROOT

METHODS = ["median_train", "carry_price", "market_drift", "segment_drift",
           "ridge", "histgb", "catboost", "ensemble"]
LEARNED = METHODS[4:]


def predict(method, train, test, features=FEATURES):
    if method in LEARNED:
        return price_predict(method, train, test, features)
    return baseline_predict(method, train, test)


def fit_records(train, test, month):
    cols = [*CAT, "month", "label_month", "median_price", "actual_price", "label_ads", "ads_count"]
    result = []
    computed = {}
    for method in METHODS:
        if method == "ensemble":
            pred = np.sqrt(computed["histgb"] * computed["catboost"])
        else:
            pred = predict(method, train, test)
        computed[method] = pred
        result.append(test[cols].assign(method=method, forecast_price=pred,
                                      max_train_label_month=train["label_month"].max(),
                                      split="dev" if month < pd.Period(CONTROL_START) else "final"))
    return result


def select_by_mae(metrics):
    dev = metrics[metrics["split"].eq("dev")].sort_values("mae_rub")
    final = metrics[metrics["split"].eq("final")].set_index("method")
    candidate = dev[dev.method.isin(LEARNED)].iloc[0].method
    preferred = dev.iloc[0].method
    boost = dev[dev.method.isin(["histgb", "catboost"])].iloc[0].method
    accepted = bool(preferred == candidate and
                    final.loc[candidate, "mae_rub"] < final.loc["carry_price", "mae_rub"])
    return {
        "candidate": candidate,
        "best_dev": preferred,
        "published_method": candidate if accepted else "carry_price",
        "accepted_learned_model": accepted,
        "ablation_base": boost,
        "selection_metric": "mae_rub_vs_carry_price",
        "future_validation_candidate": "segment_drift",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "absolute_results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    hist_path = args.data_dir / "ml_dataset.csv"
    fresh_path = args.data_dir / "drom_all_267.csv"
    hist = profile(add_features(read_prices(hist_path)))
    dataset = build_target(hist)
    months = evaluation_months()
    snapshots = []
    records = []
    for month in months:
        train = dataset[dataset["label_month"] <= month]
        test = dataset[dataset["month"] == month]
        snapshots.append((month, train, test))
        records.extend(fit_records(train, test, month))
        print(month, "complete", flush=True)
    pred = pd.concat(records, ignore_index=True)
    assert (pred["max_train_label_month"] <= pred["month"]).all()
    assert pred["forecast_price"].gt(0).all() and np.isfinite(pred["forecast_price"]).all()
    def grouped(frame, grouping):
        records = []
        for keys, values in frame.groupby(grouping):
            records.append({**dict(zip(grouping, keys)), **score(values)})
        return pd.DataFrame(records)
    initial = grouped(pred, ["split", "method"])
    initial.to_csv(args.output / "initial_metrics.csv", index=False)
    decision = select_by_mae(initial)
    boost = decision["ablation_base"]
    # Assess feature groups without changing the model selected before the final test.
    abl = []
    for month, train, test in snapshots:
        cols = list(records[0].columns[:8])
        for method, omit in [("without_macro", MACRO), ("without_event", EVENT)]:
            use = [col for col in FEATURES if col not in omit]
            prediction = predict(boost, train, test, use)
            abl.append(test[cols].assign(method=method, forecast_price=prediction,
                                       max_train_label_month=train["label_month"].max(),
                                       split="dev" if month < pd.Period(CONTROL_START) else "final"))
    pred = pd.concat([pred, *abl], ignore_index=True)
    summary = grouped(pred, ["split", "method"])
    summary.sort_values(["split", "mae_rub"]).to_csv(args.output / "metrics.csv", index=False)
    monthly = grouped(pred, ["split", "method", "month"])
    monthly.to_csv(args.output / "monthly.csv", index=False)
    pred.to_csv(args.output / "predictions.csv", index=False)
    coverage = hist.groupby("month").agg(models=("model", "size"), ads=("ads_count", "sum"),
                                        median_ads=("ads_count", "median"))
    coverage.to_csv(args.output / "coverage.csv")
    manifest = {**decision, "data_sha256": {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (hist_path, fresh_path)}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary.sort_values(["split", "mae_rub"]).to_string(index=False), flush=True)
    print(manifest, flush=True)



if __name__ == "__main__":
    main()
