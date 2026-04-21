from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(
    X: pd.DataFrame,
    categorical_features: list[str],
) -> ColumnTransformer:
    categorical = [col for col in categorical_features if col in X.columns]
    numeric = [col for col in X.columns if col not in categorical]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def fit_transform_preprocessor(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    categorical_features: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], ColumnTransformer]:
    preprocessor = make_preprocessor(X_train, categorical_features)
    X_train_arr = preprocessor.fit_transform(X_train)
    X_test_arr = preprocessor.transform(X_test)
    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    return np.asarray(X_train_arr), np.asarray(X_test_arr), feature_names, preprocessor
