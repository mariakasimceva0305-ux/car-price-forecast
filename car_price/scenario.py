"""Forecast three February listing-price scenarios."""

import argparse
import json
from pathlib import Path

import numpy as np

from .baselines import baseline_predict
from .collect import read_prices
from .evaluation import build_target, training_window
from .features import add_features, profile
from .residual import catboost_adjustment, historical_priors

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    history = profile(add_features(read_prices(args.data_dir / "ml_dataset.csv")))
    december = profile(add_features(read_prices(args.data_dir / "drom_all_267.csv")))
    if december["month"].nunique() != 1:
        raise ValueError("Expected one forecast origin")
    origin = december["month"].iloc[0]
    dataset = build_target(history)
    cutoff = min(origin, dataset["label_month"].max())
    expanding = training_window(dataset, cutoff, None)
    matched = training_window(dataset, origin, 24)
    rolling = training_window(dataset, cutoff, 24)
    if rolling["month"].nunique() != 24:
        raise ValueError("Training data do not contain 24 historical months")
    prior = historical_priors(dataset, 24)
    segment = baseline_predict("segment_drift", expanding, december)
    adjusted = catboost_adjustment(rolling, december, prior.loc[rolling.index].to_numpy())
    out = december[["brand", "model", "month", "median_price", "ads_count"]].rename(
        columns={"median_price": "carry_price_rub", "month": "forecast_origin"})
    out = out.assign(
        target_month=origin+2, segment_expanding_price_rub=np.rint(segment).astype(int),
        segment_catboost_24m_price_rub=np.rint(adjusted).astype(int))
    for method in ("segment_expanding", "segment_catboost_24m"):
        out[f"{method}_delta_rub"] = out[f"{method}_price_rub"] - out["carry_price_rub"]
        out[f"{method}_delta_pct"] = (
            100 * out[f"{method}_delta_rub"] / out["carry_price_rub"]).round(3)
    assert (out.filter(like="_price_rub") > 0).all().all()
    assert out["model"].is_unique and np.isfinite(out.filter(like="_price_rub")).all().all()
    out.to_csv(args.output / "february_2027.csv", index=False, encoding="utf-8-sig")
    config = {
        "forecast_origin": str(origin), "target_month": str(origin + 2),
        "last_observed_label_month": str(cutoff),
        "catboost_last_24_historical_origins": [str(rolling["month"].min()), str(rolling["month"].max())],
        "catboost_history_rows": len(rolling), "catboost_actual_24_window_months_present": matched["month"].nunique(),
        "expanding_history_months": expanding["month"].nunique(), "expanding_history_rows": len(expanding),
        "input_scenario": {"cb_rate": float(december["cb_rate"].iloc[0]), "cny_rate": float(december["cny_rate"].iloc[0])},
    }
    (args.output / "forecast_manifest.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config), flush=True)


if __name__ == "__main__":
    main()
