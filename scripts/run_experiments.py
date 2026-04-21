#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mi_feature_selection.experiment import ExperimentConfig, run_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run empirical feature-selection experiments for the final project."
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["communities", "nhanes", "lending"],
        choices=["communities", "nhanes", "lending", "miniboone", "diabetes", "spam"],
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["all", "fscore", "mi", "mrmr", "cmi", "pid", "l1"],
        choices=["all", "fscore", "mi", "mrmr", "cmi", "pid", "l1", "rfe"],
    )
    parser.add_argument("--ks", nargs="+", type=int, default=[5, 10, 20, 50])
    parser.add_argument(
        "--models",
        nargs="+",
        default=["linear", "tree"],
        choices=["linear", "tree", "gb"],
    )
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=15)
    parser.add_argument("--lending-per-class", type=int, default=50_000)
    parser.add_argument("--max-score-rows", type=int, default=20_000)
    parser.add_argument("--quick", action="store_true", help="Use smaller samples for a fast smoke run.")
    parser.add_argument("--quiet", action="store_true", help="Suppress live progress output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        datasets=args.datasets,
        methods=args.methods,
        ks=args.ks,
        model_names=args.models,
        test_size=args.test_size,
        random_state=args.random_state,
        lending_per_class=args.lending_per_class,
        max_score_rows=args.max_score_rows,
        quick=args.quick,
        verbose=not args.quiet,
    )
    results, selected = run_experiments(config)
    print(f"Wrote {len(results)} result rows to {args.output_dir}/results.csv")
    print(f"Wrote {len(selected)} selected-feature rows to {args.output_dir}/selected_features.csv")
    print(results.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
