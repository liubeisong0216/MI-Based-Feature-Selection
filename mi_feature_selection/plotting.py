from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs") / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _primary_metric(problem_type: str) -> tuple[str, str]:
    if problem_type == "classification":
        return "auc", "AUC"
    return "r2", "R2"


def make_plots(results: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    for dataset, df_dataset in results.groupby("dataset"):
        problem_type = str(df_dataset["problem_type"].iloc[0])
        metric, metric_label = _primary_metric(problem_type)
        if metric in df_dataset.columns:
            for model, df_model in df_dataset.groupby("model"):
                plt.figure(figsize=(8, 5))
                sns.lineplot(data=df_model, x="k", y=metric, hue="method", marker="o")
                plt.title(f"{dataset}: {metric_label} vs selected features ({model})")
                plt.xlabel("Number of selected encoded features")
                plt.ylabel(metric_label)
                plt.tight_layout()
                plt.savefig(plot_dir / f"{dataset}_{model}_{metric}_vs_k.png", dpi=200)
                plt.close()

        plt.figure(figsize=(8, 5))
        redundancy = df_dataset.drop_duplicates(["method", "k"])[["method", "k", "redundancy_abs_corr"]]
        sns.lineplot(data=redundancy, x="k", y="redundancy_abs_corr", hue="method", marker="o")
        plt.title(f"{dataset}: average absolute correlation among selected features")
        plt.xlabel("Number of selected encoded features")
        plt.ylabel("Average abs correlation")
        plt.tight_layout()
        plt.savefig(plot_dir / f"{dataset}_redundancy_vs_k.png", dpi=200)
        plt.close()

    plt.figure(figsize=(10, 5))
    time_df = results.drop_duplicates(["dataset", "method", "k"])[
        ["dataset", "method", "selection_time_sec"]
    ]
    sns.barplot(data=time_df, x="dataset", y="selection_time_sec", hue="method")
    plt.yscale("log")
    plt.title("Feature selection runtime")
    plt.xlabel("Dataset")
    plt.ylabel("Selection time, seconds (log scale)")
    plt.tight_layout()
    plt.savefig(plot_dir / "selection_runtime.png", dpi=200)
    plt.close()
