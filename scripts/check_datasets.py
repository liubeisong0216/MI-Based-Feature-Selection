#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mi_feature_selection.data import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect project datasets after task construction.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--datasets", nargs="+", default=["communities", "nhanes", "lending", "miniboone", "diabetes", "spam"])
    parser.add_argument("--lending-per-class", type=int, default=5_000)
    args = parser.parse_args()

    for name in args.datasets:
        task = load_dataset(name, args.data_dir, lending_per_class=args.lending_per_class)
        print(f"\n{task.name}")
        print(f"  description: {task.description}")
        print(f"  problem_type: {task.problem_type}")
        print(f"  X shape: {task.X.shape}")
        print(f"  y distribution/summary:")
        print(task.y.value_counts().sort_index() if task.problem_type == "classification" else task.y.describe())
        print(f"  categorical features: {len(task.categorical_features)}")


if __name__ == "__main__":
    main()
