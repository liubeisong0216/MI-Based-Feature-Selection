from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import RFE, f_classif, f_regression, mutual_info_classif, mutual_info_regression
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.utils._testing import ignore_warnings


@dataclass
class SelectionResult:
    method: str
    k: int
    indices: np.ndarray
    scores: np.ndarray | None
    elapsed_seconds: float


def _subsample_rows(
    X: np.ndarray,
    y: np.ndarray,
    max_rows: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    if X.shape[0] <= max_rows:
        return X, y
    rng = np.random.default_rng(random_state)
    idx = rng.choice(X.shape[0], size=max_rows, replace=False)
    return X[idx], y[idx]


def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    scores = np.where(np.isfinite(scores), scores, -np.inf)
    return np.argsort(scores)[::-1][:k]


def _digitize_vector(values: np.ndarray, max_bins: int = 5) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("Expected a 1D vector for discretization.")
    nan_mask = ~np.isfinite(values)
    clean = values[~nan_mask]
    if clean.size == 0:
        return np.zeros_like(values, dtype=int)
    unique = np.unique(clean)
    if unique.size <= max_bins:
        mapping = {value: idx for idx, value in enumerate(unique)}
        out = np.array([mapping.get(value, -1) for value in values], dtype=int)
    else:
        quantiles = np.linspace(0.0, 1.0, max_bins + 1)
        bins = np.quantile(clean, quantiles)
        bins = np.unique(bins)
        if bins.size <= 2:
            out = np.zeros_like(values, dtype=int)
        else:
            out = np.digitize(values, bins[1:-1], right=False).astype(int)
    if nan_mask.any():
        out[nan_mask] = out.max(initial=0) + 1
    return out


def _prepare_discrete_views(
    X: np.ndarray,
    y: np.ndarray,
    problem_type: str,
    feature_bins: int = 5,
    target_bins: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    X_disc = np.column_stack([_digitize_vector(X[:, idx], max_bins=feature_bins) for idx in range(X.shape[1])])
    if problem_type == "classification":
        y_disc = y.astype(int)
    else:
        y_disc = _digitize_vector(y.astype(float), max_bins=target_bins)
    return X_disc, y_disc


def _entropy_discrete(*vectors: np.ndarray) -> float:
    stacked = np.column_stack(vectors)
    _, counts = np.unique(stacked, axis=0, return_counts=True)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-(probs * np.log(probs)).sum())


def _mutual_information_discrete(x: np.ndarray, y: np.ndarray) -> float:
    return _entropy_discrete(x) + _entropy_discrete(y) - _entropy_discrete(x, y)


def _conditional_mutual_information_discrete(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    return (
        _entropy_discrete(x, z)
        + _entropy_discrete(y, z)
        - _entropy_discrete(z)
        - _entropy_discrete(x, y, z)
    )


def _relevance_scores(
    X: np.ndarray,
    y: np.ndarray,
    problem_type: str,
    random_state: int,
) -> np.ndarray:
    if problem_type == "classification":
        return mutual_info_classif(X, y, random_state=random_state, discrete_features=False)
    return mutual_info_regression(X, y, random_state=random_state, discrete_features=False)


def _f_scores(X: np.ndarray, y: np.ndarray, problem_type: str) -> np.ndarray:
    if problem_type == "classification":
        scores, _ = f_classif(X, y)
    else:
        scores, _ = f_regression(X, y)
    return scores


def _mrmr_indices(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    problem_type: str,
    random_state: int,
    beta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    relevance = _relevance_scores(X, y, problem_type, random_state)
    relevance = np.where(np.isfinite(relevance), relevance, 0.0)

    X_centered = X - np.nanmean(X, axis=0)
    std = np.nanstd(X_centered, axis=0)
    std[std == 0] = 1.0
    X_scaled = X_centered / std
    corr = np.corrcoef(X_scaled, rowvar=False)
    corr = np.nan_to_num(np.abs(corr), nan=0.0, posinf=0.0, neginf=0.0)

    selected: list[int] = []
    available = np.ones(X.shape[1], dtype=bool)
    for _ in range(k):
        if not selected:
            score = relevance.copy()
        else:
            redundancy = corr[:, selected].mean(axis=1)
            score = relevance - beta * redundancy
        score[~available] = -np.inf
        choice = int(np.argmax(score))
        selected.append(choice)
        available[choice] = False
    return np.asarray(selected, dtype=int), relevance


def _cmi_indices(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    problem_type: str,
) -> tuple[np.ndarray, np.ndarray]:
    X_disc, y_disc = _prepare_discrete_views(X, y, problem_type)
    relevance = np.array([_mutual_information_discrete(X_disc[:, idx], y_disc) for idx in range(X_disc.shape[1])])
    selected: list[int] = []
    available = np.ones(X.shape[1], dtype=bool)

    for _ in range(k):
        if not selected:
            score = relevance.copy()
        else:
            score = relevance.copy()
            for idx in np.where(available)[0]:
                cmi_values = [
                    _conditional_mutual_information_discrete(X_disc[:, idx], y_disc, X_disc[:, chosen])
                    for chosen in selected
                ]
                score[idx] = relevance[idx] + float(np.mean(cmi_values))
        score[~available] = -np.inf
        choice = int(np.argmax(score))
        selected.append(choice)
        available[choice] = False

    return np.asarray(selected, dtype=int), relevance


def _pid_indices(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    problem_type: str,
) -> tuple[np.ndarray, np.ndarray]:
    X_disc, y_disc = _prepare_discrete_views(X, y, problem_type)
    relevance = np.array([_mutual_information_discrete(X_disc[:, idx], y_disc) for idx in range(X_disc.shape[1])])
    selected: list[int] = []
    available = np.ones(X.shape[1], dtype=bool)

    for _ in range(k):
        if not selected:
            score = relevance.copy()
        else:
            score = relevance.copy()
            for idx in np.where(available)[0]:
                interaction_terms = []
                for chosen in selected:
                    cmi = _conditional_mutual_information_discrete(X_disc[:, idx], y_disc, X_disc[:, chosen])
                    interaction_terms.append(relevance[idx] - cmi)
                interaction_terms = np.asarray(interaction_terms, dtype=float)
                redundancy = np.clip(interaction_terms, a_min=0.0, a_max=None).mean()
                synergy = np.clip(-interaction_terms, a_min=0.0, a_max=None).mean()
                score[idx] = relevance[idx] - redundancy + synergy
        score[~available] = -np.inf
        choice = int(np.argmax(score))
        selected.append(choice)
        available[choice] = False

    return np.asarray(selected, dtype=int), relevance


@ignore_warnings(category=ConvergenceWarning)
def _l1_indices(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    problem_type: str,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    if problem_type == "classification":
        model = LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=0.2,
            class_weight="balanced",
            max_iter=2000,
            random_state=random_state,
        )
        model.fit(X, y)
        scores = np.abs(model.coef_).mean(axis=0)
    else:
        model = Lasso(alpha=0.001, max_iter=5000, random_state=random_state)
        model.fit(X, y)
        scores = np.abs(model.coef_)
    return _top_k(scores, k), scores


def _rfe_indices(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    problem_type: str,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    if problem_type == "classification":
        estimator = LogisticRegression(
            solver="liblinear",
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        )
    else:
        estimator = Ridge(alpha=1.0, random_state=random_state)
    selector = RFE(estimator=estimator, n_features_to_select=k, step=0.2)
    selector.fit(X, y)
    ranking = selector.ranking_.astype(float)
    scores = -ranking
    indices = np.where(selector.support_)[0]
    indices = indices[np.argsort(ranking[indices])]
    return indices, scores


def select_features(
    method: str,
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    problem_type: str,
    random_state: int = 15,
    max_score_rows: int = 20_000,
) -> SelectionResult:
    method = method.lower()
    k = min(int(k), X.shape[1])
    start = perf_counter()

    if method == "all":
        indices = np.arange(X.shape[1])
        scores = None
    else:
        method_cap = 5_000 if method in {"cmi", "pid"} else max_score_rows
        X_score, y_score = _subsample_rows(X, y, min(max_score_rows, method_cap), random_state)
        if method in {"fscore", "correlation", "f_test"}:
            scores = _f_scores(X_score, y_score, problem_type)
            indices = _top_k(scores, k)
        elif method in {"mi", "mutual_info"}:
            scores = _relevance_scores(X_score, y_score, problem_type, random_state)
            indices = _top_k(scores, k)
        elif method == "mrmr":
            indices, scores = _mrmr_indices(X_score, y_score, k, problem_type, random_state)
        elif method == "cmi":
            indices, scores = _cmi_indices(X_score, y_score, k, problem_type)
        elif method == "pid":
            indices, scores = _pid_indices(X_score, y_score, k, problem_type)
        elif method == "l1":
            indices, scores = _l1_indices(X_score, y_score, k, problem_type, random_state)
        elif method == "rfe":
            indices, scores = _rfe_indices(X_score, y_score, k, problem_type, random_state)
        else:
            raise ValueError(f"Unknown feature selection method: {method}")

    elapsed = perf_counter() - start
    return SelectionResult(method=method, k=len(indices), indices=indices, scores=scores, elapsed_seconds=elapsed)


def average_abs_correlation(X: np.ndarray, indices: np.ndarray, max_rows: int = 20_000, random_state: int = 15) -> float:
    if len(indices) <= 1:
        return 0.0
    X_sub, _ = _subsample_rows(X[:, indices], np.zeros(X.shape[0]), max_rows, random_state)
    corr = np.corrcoef(X_sub, rowvar=False)
    corr = np.nan_to_num(np.abs(corr), nan=0.0, posinf=0.0, neginf=0.0)
    upper = np.triu_indices_from(corr, k=1)
    if len(upper[0]) == 0:
        return 0.0
    return float(corr[upper].mean())
