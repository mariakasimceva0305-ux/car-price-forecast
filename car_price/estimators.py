"""Fitted regressors of relative log-price change."""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import FEATURES
from .settings import CAT

def fit_predict(name, train, test, features=FEATURES):
    if name == "ensemble":
        return (fit_predict("histgb", train, test, features) +
                fit_predict("catboost", train, test, features)) / 2

    x_train = train[features].copy()
    x_test = test[features].copy()
    if name == "histgb":
        for col in CAT:
            x_train[col] = x_train[col].astype("category")
            x_test[col] = pd.Categorical(x_test[col], categories=x_train[col].cat.categories)
        estimator = HistGradientBoostingRegressor(
            loss="absolute_error", categorical_features=CAT, max_iter=300,
            learning_rate=0.03, max_depth=4, min_samples_leaf=25,
            l2_regularization=2, random_state=42, early_stopping=False)
    elif name == "catboost":
        estimator = CatBoostRegressor(
            loss_function="MAE", iterations=350, depth=5, learning_rate=0.04,
            cat_features=CAT, random_seed=42, thread_count=2, verbose=False,
            allow_writing_files=False)
    elif name == "ridge":
        numerics = [col for col in features if col not in CAT]
        preprocess = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numerics),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ])
        estimator = make_pipeline(preprocess, Ridge(alpha=20))
    else:
        raise ValueError(f"Unknown method {name}")
    estimator.fit(x_train, train["target"])
    return estimator.predict(x_test)


def price_predict(name, train, test, features=FEATURES):
    return test["median_price"].to_numpy() * np.exp(fit_predict(name, train, test, features))
