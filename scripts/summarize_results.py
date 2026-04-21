#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def primary_metric(problem_type: str) -> tuple[str, bool]:
    if problem_type == "classification":
        return "auc", False
    return "rmse", True


def main() -> None:
    parser = argparse.ArgumentParser(description="Create compact summary tables for the report.")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--top-n-features", type=int, default=15)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    results_path = output_dir / "results.csv"
    features_path = output_dir / "selected_features.csv"
    if not results_path.exists():
        raise FileNotFoundError(f"Missing {results_path}. Run scripts/run_experiments.py first.")

    results = pd.read_csv(results_path)
    summary_rows = []
    for (dataset, model), group in results.groupby(["dataset", "model"]):
        problem_type = str(group["problem_type"].iloc[0])
        metric, lower_is_better = primary_metric(problem_type)
        ranked = group.sort_values(metric, ascending=lower_is_better)
        best = ranked.iloc[0].to_dict()
        summary_rows.append(
            {
                "dataset": dataset,
                "model": model,
                "problem_type": problem_type,
                "best_method": best["method"],
                "best_k": int(best["k"]),
                "primary_metric": metric,
                "primary_metric_value": best[metric],
                "selection_time_sec": best["selection_time_sec"],
                "fit_time_sec": best["fit_time_sec"],
                "redundancy_abs_corr": best["redundancy_abs_corr"],
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "summary_best_by_dataset_model.csv", index=False)

    if features_path.exists():
        features = pd.read_csv(features_path)
        top_features = (
            features.sort_values(["dataset", "method", "k", "rank"])
            .groupby(["dataset", "method", "k"])
            .head(args.top_n_features)
        )
        top_features.to_csv(output_dir / "summary_top_features.csv", index=False)

    print(summary.to_string(index=False))
    print(f"\nWrote summaries to {output_dir}")


if __name__ == "__main__":
    main()
