"""CatBoost correction to a historical segment trend."""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from .baselines import baseline_predict
from .evaluation import training_window
from .features import FEATURES
from .settings import CAT

LEARNED_FEATURES = CAT + ["price_band", "age_band"] + [col for col in FEATURES if col not in CAT]


def weights(training):
    # Both endpoints contribute to reliability of a price change.
    count = np.minimum(training["ads_count"], training["label_ads"])
    return np.sqrt(np.clip(count / 20, .05, 1)) * np.sqrt(training["median_price"] / 1e6)


def segment_log(train, test):
    return np.log(baseline_predict("segment_drift", train, test) / test["median_price"].to_numpy())


def catboost_adjustment(train, test, prior):
    residual = train["target"].to_numpy() - prior
    lower, upper = np.quantile(residual, [.025, .975])
    model = CatBoostRegressor(
        loss_function="MAE", cat_features=CAT + ["price_band", "age_band"],
        depth=4, iterations=225, learning_rate=.035, thread_count=2, random_seed=42,
        verbose=False, allow_writing_files=False)
    model.fit(train[LEARNED_FEATURES], np.clip(residual, lower, upper), sample_weight=weights(train))
    trend = segment_log(train, test)
    predicted = model.predict(test[LEARNED_FEATURES])
    return test["median_price"].to_numpy() * np.exp(trend + predicted)


def historical_priors(dataset, size):
    prior = pd.Series(0.0, index=dataset.index)
    for month, frame in dataset.groupby("month"):
        train = training_window(dataset, month, size)
        if not train.empty:
            prior.loc[frame.index] = segment_log(train, frame)
    return prior
