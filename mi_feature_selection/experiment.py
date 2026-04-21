from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from .data import DatasetTask, load_dataset
from .metrics import evaluate_model
from .models import build_models
from .plotting import make_plots
from .preprocessing import fit_transform_preprocessor
from .selectors import average_abs_correlation, select_features


@dataclass
class ExperimentConfig:
    data_dir: str = "data"
    output_dir: str = "outputs"
    datasets: list[str] = field(default_factory=lambda: ["communities", "nhanes", "lending"])
    methods: list[str] = field(default_factory=lambda: ["all", "fscore", "mi", "mrmr", "cmi", "pid", "l1"])
    ks: list[int] = field(default_factory=lambda: [5, 10, 20, 50])
    model_names: list[str] = field(default_factory=lambda: ["linear", "tree"])
    test_size: float = 0.25
    random_state: int = 15
    lending_per_class: int = 50_000
    max_score_rows: int = 20_000
    quick: bool = False
    verbose: bool = True


def _format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remaining = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {remaining:.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes)}m {remaining:.1f}s"


def _primary_metric_name(problem_type: str) -> str:
    return "auc" if problem_type == "classification" else "rmse"


def _count_dataset_steps(task: DatasetTask, config: ExperimentConfig, n_encoded_features: int, n_models: int) -> int:
    total = 0
    for method in config.methods:
        if method == "all":
            k_values = [n_encoded_features]
        else:
            k_values = sorted({min(k, n_encoded_features) for k in config.ks if k > 0})
        total += len(k_values) * n_models
    return total


def _maybe_quick_sample(task: DatasetTask, random_state: int) -> DatasetTask:
    if task.name == "lending_club":
        max_rows = 12_000
    else:
        max_rows = 3_000
    if len(task.y) <= max_rows:
        return task
    df = task.X.copy()
    df["_target"] = task.y.to_numpy()
    if task.problem_type == "classification":
        samples = []
        per_class = max_rows // df["_target"].nunique()
        for _, group in df.groupby("_target"):
            samples.append(group.sample(min(len(group), per_class), random_state=random_state))
        sampled = pd.concat(samples, ignore_index=True).sample(frac=1, random_state=random_state)
    else:
        sampled = df.sample(n=max_rows, random_state=random_state)
    y = sampled.pop("_target").reset_index(drop=True)
    return DatasetTask(
        name=task.name,
        problem_type=task.problem_type,
        X=sampled.reset_index(drop=True),
        y=y,
        categorical_features=task.categorical_features,
        target_name=task.target_name,
        description=task.description,
    )


def _split_task(task: DatasetTask, config: ExperimentConfig):
    stratify = task.y if task.problem_type == "classification" and task.y.nunique() > 1 else None
    return train_test_split(
        task.X,
        task.y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=stratify,
    )


def run_single_dataset(
    task: DatasetTask,
    config: ExperimentConfig,
    dataset_index: int | None = None,
    total_datasets: int | None = None,
    global_start: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if config.quick:
        task = _maybe_quick_sample(task, config.random_state)

    X_train, X_test, y_train, y_test = _split_task(task, config)
    X_train_arr, X_test_arr, feature_names, _ = fit_transform_preprocessor(
        X_train,
        X_test,
        task.categorical_features,
    )
    y_train_arr = y_train.to_numpy()
    y_test_arr = y_test.to_numpy()
    n_features = X_train_arr.shape[1]

    rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []
    models = build_models(task.problem_type, config.model_names, config.random_state)
    dataset_step = 0
    dataset_total_steps = _count_dataset_steps(task, config, n_features, len(models))
    dataset_start = perf_counter()

    if config.verbose:
        dataset_label = task.name
        if dataset_index is not None and total_datasets is not None:
            dataset_label = f"dataset {dataset_index}/{total_datasets} | {task.name}"
        print(
            f"[start] {dataset_label}: rows={len(task.y)}, original_features={task.X.shape[1]}, "
            f"encoded_features={n_features}, total_steps={dataset_total_steps}",
            flush=True,
        )

    for method in config.methods:
        if method == "all":
            k_values = [n_features]
        else:
            k_values = sorted({min(k, n_features) for k in config.ks if k > 0})

        for k in k_values:
            selection = select_features(
                method,
                X_train_arr,
                y_train_arr,
                k,
                task.problem_type,
                random_state=config.random_state,
                max_score_rows=config.max_score_rows,
            )
            selected = selection.indices
            selected_names = [feature_names[idx] for idx in selected]
            redundancy = average_abs_correlation(
                X_train_arr,
                selected,
                max_rows=config.max_score_rows,
                random_state=config.random_state,
            )

            for rank, feature in enumerate(selected_names, start=1):
                feature_rows.append(
                    {
                        "dataset": task.name,
                        "problem_type": task.problem_type,
                        "method": method,
                        "k": len(selected),
                        "rank": rank,
                        "feature": feature,
                    }
                )

            X_train_sel = X_train_arr[:, selected]
            X_test_sel = X_test_arr[:, selected]
            for model_name, base_model in models.items():
                dataset_step += 1
                prefix = f"[{task.name} {dataset_step}/{dataset_total_steps}]"
                if config.verbose:
                    print(
                        f"{prefix} method={method} k={len(selected)} model={model_name} "
                        f"selection={selection.elapsed_seconds:.2f}s",
                        flush=True,
                    )
                model = clone(base_model)
                fit_start = perf_counter()
                model.fit(X_train_sel, y_train_arr)
                fit_time = perf_counter() - fit_start

                predict_start = perf_counter()
                metrics = evaluate_model(model, X_test_sel, y_test_arr, task.problem_type)
                predict_time = perf_counter() - predict_start

                row = {
                    "dataset": task.name,
                    "description": task.description,
                    "problem_type": task.problem_type,
                    "target": task.target_name,
                    "n_rows": len(task.y),
                    "n_original_features": task.X.shape[1],
                    "n_encoded_features": n_features,
                    "method": method,
                    "k": len(selected),
                    "model": model_name,
                    "selection_time_sec": selection.elapsed_seconds,
                    "fit_time_sec": fit_time,
                    "predict_time_sec": predict_time,
                    "redundancy_abs_corr": redundancy,
                }
                row.update(metrics)
                rows.append(row)

                if config.verbose:
                    primary_metric = _primary_metric_name(task.problem_type)
                    metric_value = row.get(primary_metric, float("nan"))
                    elapsed_dataset = perf_counter() - dataset_start
                    message = (
                        f"{prefix} done fit={fit_time:.2f}s predict={predict_time:.2f}s "
                        f"{primary_metric}={metric_value:.4f} elapsed={_format_seconds(elapsed_dataset)}"
                    )
                    if global_start is not None:
                        message += f" total_elapsed={_format_seconds(perf_counter() - global_start)}"
                    print(message, flush=True)

    if config.verbose:
        print(
            f"[done] {task.name}: completed {dataset_total_steps} steps in {_format_seconds(perf_counter() - dataset_start)}",
            flush=True,
        )

    return pd.DataFrame(rows), pd.DataFrame(feature_rows)


def run_experiments(config: ExperimentConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[pd.DataFrame] = []
    all_features: list[pd.DataFrame] = []
    global_start = perf_counter()
    total_datasets = len(config.datasets)
    for dataset_index, dataset_name in enumerate(config.datasets, start=1):
        task = load_dataset(
            dataset_name,
            data_dir=config.data_dir,
            lending_per_class=config.lending_per_class if not config.quick else min(config.lending_per_class, 6_000),
            random_state=config.random_state,
        )
        results, selected_features = run_single_dataset(
            task,
            config,
            dataset_index=dataset_index,
            total_datasets=total_datasets,
            global_start=global_start,
        )
        all_results.append(results)
        all_features.append(selected_features)

        results.to_csv(output_dir / f"results_{task.name}.csv", index=False)
        selected_features.to_csv(output_dir / f"selected_features_{task.name}.csv", index=False)
        if config.verbose:
            print(
                f"[saved] {task.name}: wrote partial results to {output_dir / f'results_{task.name}.csv'}",
                flush=True,
            )

    results_df = pd.concat(all_results, ignore_index=True)
    features_df = pd.concat(all_features, ignore_index=True)
    results_df.to_csv(output_dir / "results.csv", index=False)
    features_df.to_csv(output_dir / "selected_features.csv", index=False)
    make_plots(results_df, output_dir)
    if config.verbose:
        print(f"[done] all experiments finished in {_format_seconds(perf_counter() - global_start)}", flush=True)
    return results_df, features_df
