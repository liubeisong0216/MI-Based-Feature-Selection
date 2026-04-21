from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge


def build_models(problem_type: str, model_names: list[str], random_state: int = 15) -> dict[str, object]:
    models: dict[str, object] = {}
    for name in model_names:
        normalized = name.lower()
        if problem_type == "classification":
            if normalized in {"linear", "logistic", "logreg"}:
                models["logistic"] = LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=random_state,
                )
            elif normalized in {"tree", "rf", "random_forest"}:
                models["random_forest"] = RandomForestClassifier(
                    n_estimators=200,
                    min_samples_leaf=3,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                )
            elif normalized in {"gb", "boosting", "histgb"}:
                models["hist_gradient_boosting"] = HistGradientBoostingClassifier(
                    max_iter=200,
                    random_state=random_state,
                )
            else:
                raise ValueError(f"Unknown classification model: {name}")
        else:
            if normalized in {"linear", "ridge"}:
                models["ridge"] = Ridge(alpha=1.0, random_state=random_state)
            elif normalized in {"tree", "rf", "random_forest"}:
                models["random_forest"] = RandomForestRegressor(
                    n_estimators=200,
                    min_samples_leaf=3,
                    n_jobs=-1,
                    random_state=random_state,
                )
            elif normalized in {"gb", "boosting", "histgb"}:
                models["hist_gradient_boosting"] = HistGradientBoostingRegressor(
                    max_iter=200,
                    random_state=random_state,
                )
            else:
                raise ValueError(f"Unknown regression model: {name}")
    return models
