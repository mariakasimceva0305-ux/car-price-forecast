"""Audit aggregated data or prepare monthly Drom listing aggregates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

AGGREGATE = ["month", "brand", "model", "median_price", "ads_count",
             "median_vol", "median_mileage", "median_age"]
RAW = ["snapshot_date", "listing_id", "brand", "model", "price_rub",
       "engine_l", "mileage_km", "year"]


def read_prices(path):
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(AGGREGATE) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    frame = frame[AGGREGATE].copy()
    frame["month"] = pd.PeriodIndex(frame["month"], freq="M")
    if frame[["month","brand","model"]].isna().any().any():
        raise ValueError(f"{path.name}: incomplete keys")
    if frame.duplicated(["brand","model","month"]).any():
        raise ValueError(f"{path.name}: duplicated month/brand/model")
    if not np.isfinite(frame[AGGREGATE[3:]].to_numpy()).all():
        raise ValueError(f"{path.name}: invalid numeric fields")
    if not (frame["median_price"].gt(0) & frame["ads_count"].ge(1)).all():
        raise ValueError(f"{path.name}: invalid price or listing count")
    return frame.sort_values(["model","brand","month"]).reset_index(drop=True)


def aggregate(raw):
    missing = set(RAW) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)}")
    raw = raw[RAW].drop_duplicates().copy()
    raw["snapshot_date"] = pd.to_datetime(raw["snapshot_date"], errors="coerce")
    raw["month"] = raw["snapshot_date"].dt.to_period("M")
    raw["brand"] = raw["brand"].astype("string").str.strip().str.lower()
    raw["model"] = raw["model"].astype("string").str.strip()
    for col in ("price_rub","engine_l","mileage_km","year"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw["age"] = raw["snapshot_date"].dt.year - raw["year"]
    raw = raw.dropna(subset=[*RAW,"age"])
    valid = (raw["price_rub"].gt(0) & raw["engine_l"].ge(0) &
             raw["mileage_km"].ge(0) & raw["age"].between(0,100) &
             raw["brand"].ne("") & raw["model"].ne("") &
             raw["listing_id"].astype("string").str.strip().ne(""))
    raw = raw[valid].copy()
    if raw.duplicated(["listing_id","snapshot_date"]).any():
        raise ValueError("Conflicting rows for the same listing/date")
    latest = raw.sort_values("snapshot_date").drop_duplicates(["month","listing_id"],keep="last")
    return latest.groupby(["month","brand","model"],as_index=False).agg(
        median_price=("price_rub","median"),ads_count=("listing_id","size"),
        median_vol=("engine_l","median"),median_mileage=("mileage_km","median"),
        median_age=("age","median"))


def audit(data_dir, output):
    history_path = data_dir / "ml_dataset.csv"
    forecast_path = data_dir / "drom_all_267.csv"
    history = read_prices(history_path)
    forecast = read_prices(forecast_path)
    if forecast["month"].nunique() != 1:
        raise ValueError("Forecast input must contain one month")
    coverage = history.groupby("month").agg(
        models=("model","size"), listings=("ads_count","sum"), median_listings=("ads_count","median"))
    output.mkdir(parents=True,exist_ok=True)
    coverage.to_csv(output/"coverage.csv")
    manifest = {
        "history_rows":len(history), "history_months":history["month"].nunique(),
        "history_start":str(history["month"].min()),"history_end":str(history["month"].max()),
        "forecast_rows":len(forecast),"forecast_origin":str(forecast["month"].iloc[0]),
        "brands":history["brand"].nunique(),"models":history["model"].nunique(),
        "sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (history_path,forecast_path)}}
    (output/"inputs.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("audit", help="Validate the two aggregated inputs")
    check.add_argument("--data-dir", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    build = sub.add_parser("aggregate", help="Aggregate a row-level listing export")
    build.add_argument("--raw", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command=="audit":
        audit(args.data_dir,args.output)
    else:
        frame = pd.read_csv(args.raw, encoding="utf-8-sig", dtype={"listing_id":"string"})
        args.output.parent.mkdir(parents=True,exist_ok=True)
        aggregate(frame).to_csv(args.output,index=False,encoding="utf-8-sig")
        read_prices(args.output)


if __name__=="__main__":
    main()

