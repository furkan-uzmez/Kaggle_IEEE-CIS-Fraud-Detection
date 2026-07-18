from __future__ import annotations

from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def prior_positive_rate(y_train) -> float:
    """Constant score = empirical positive rate on train labels."""
    y = np.asarray(y_train)
    if y.size == 0:
        raise ValueError("y_train must be non-empty")
    return float(np.mean(y))


def prior_predict(y_train) -> float:
    """Alias used by the plan; same as prior_positive_rate."""
    return prior_positive_rate(y_train)


class _PandasNAToObject(BaseEstimator, TransformerMixin):
    """Coerce pandas StringDtype / pd.NA to object + np.nan for sklearn imputers."""

    def fit(self, X, y=None):  # noqa: ANN001
        return self

    def transform(self, X):  # noqa: ANN001
        if isinstance(X, pd.DataFrame):
            out = X.copy()
            for col in out.columns:
                s = out[col]
                out[col] = s.astype(object).where(s.notna(), np.nan)
            return out
        arr = np.asarray(X, dtype=object)
        # replace pd.NA / None with np.nan for dense object arrays
        mask = pd.isna(arr)
        if mask.any():
            arr = arr.copy()
            arr[mask] = np.nan
        return arr


def fit_logreg(
    X_train: pd.DataFrame,
    y_train,
    cat_cols: Sequence[str],
    num_cols: Sequence[str],
    *,
    seed: int = 42,
    max_iter: int = 1000,
) -> Pipeline:
    """Sklearn Pipeline: fold-local impute / OHE / scale + logistic regression.

    All stateful transforms fit only on the provided train fold.
    """
    num_cols = list(num_cols)
    cat_cols = list(cat_cols)

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            steps=[
                # sklearn SimpleImputer cannot handle pandas StringDtype / pd.NA
                ("as_object", _PandasNAToObject()),
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "ohe",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    if not transformers:
        raise ValueError("fit_logreg requires at least one numeric or categorical column")

    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    clf = LogisticRegression(max_iter=max_iter, random_state=seed)
    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])
    pipe.fit(X_train, y_train)
    return pipe


def fit_lgbm(
    X_train: pd.DataFrame,
    y_train,
    cat_cols: Sequence[str] | None = None,
    *,
    seed: int = 42,
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    num_leaves: int = 63,
    scale_pos_weight: float | None = None,
    device: str | None = None,
    **lgbm_kwargs: Any,
) -> lgb.LGBMClassifier:
    """LightGBM with native NaN handling (no global impute).

    Object/category columns listed in ``cat_cols`` are cast to pandas
    ``category`` dtype so LightGBM can treat them as categorical.
    """
    cat_cols = list(cat_cols or [])
    X = X_train.copy()
    for col in cat_cols:
        if col in X.columns:
            X[col] = X[col].astype("category")

    params: dict[str, Any] = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "num_leaves": num_leaves,
        "random_state": seed,
        "verbosity": -1,
    }
    if scale_pos_weight is not None:
        params["scale_pos_weight"] = scale_pos_weight
    if device is not None:
        params["device"] = device
    params.update(lgbm_kwargs)

    model = lgb.LGBMClassifier(**params)
    model.fit(X, y_train, categorical_feature=cat_cols if cat_cols else "auto")
    return model
