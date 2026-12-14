"""Verify the frozen historical results and the scenario arithmetic."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def verify_results(root):
    pred = pd.read_csv(root/"windows"/"predictions.csv")
    assert not pred.duplicated(["brand","model","month","method","window"]).any()
    assert (pd.PeriodIndex(pred["label_month"],freq="M")
            == pd.PeriodIndex(pred["month"],freq="M") + 2).all()
    counts = pred.groupby(["split","method","window"]).size()
    assert counts.loc["final"].eq(620).all() and counts.loc["dev"].eq(4063).all()
    windows = pd.read_csv(root/"windows"/"training_windows.csv")
    assert (windows["last_label"] <= windows["month"]).all()
    for label, months in (("12m",12),("24m",24)):
        current = windows[windows["window"]==label]
        start = pd.PeriodIndex(current["first_origin"],freq="M").astype(int)
        end = pd.PeriodIndex(current["last_origin"],freq="M").astype(int)
        assert np.all(end-start+1==months)
    choices = pd.read_csv(root/"scenario"/"february_2027.csv", encoding="utf-8-sig")
    assert choices["model"].nunique()==len(choices)==239
    assert choices["target_month"].eq("2027-02").all()
    for model in ("segment_expanding","segment_catboost_24m"):
        delta = choices[f"{model}_price_rub"] - choices["carry_price_rub"]
        assert np.allclose(delta,choices[f"{model}_delta_rub"])
        assert np.allclose(np.round(delta/choices["carry_price_rub"]*100,3),choices[f"{model}_delta_pct"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    verify_results(parser.parse_args().results)
    print("Validated the horizon, training windows, forecast keys and scenario deltas.")

