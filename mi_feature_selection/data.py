from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class DatasetTask:
    name: str
    problem_type: str
    X: pd.DataFrame
    y: pd.Series
    categorical_features: list[str]
    target_name: str
    description: str


def _existing_columns(path: Path, columns: Iterable[str]) -> list[str]:
    header = pd.read_csv(path, nrows=0).columns
    return [col for col in columns if col in header]


def _clean_percent_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns and df[col].dtype == object:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace("%", "", regex=False)
                .str.strip()
                .replace({"nan": np.nan, "": np.nan})
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_generic_outcome_classification(
    data_dir: str | Path,
    folder: str,
    dataset_name: str,
    description: str,
    target_name: str = "Outcome",
) -> DatasetTask:
    path = Path(data_dir) / folder / f"{folder}.csv"
    df = pd.read_csv(path)
    if target_name not in df.columns:
        raise ValueError(f"Expected target column {target_name!r} in {path}")

    y = pd.to_numeric(df[target_name], errors="coerce")
    X = df.drop(columns=[target_name]).apply(pd.to_numeric, errors="coerce")
    keep = y.notna()
    y = y.loc[keep].astype(int).reset_index(drop=True)
    X = X.loc[keep].reset_index(drop=True)

    return DatasetTask(
        name=dataset_name,
        problem_type="classification",
        X=X,
        y=y,
        categorical_features=[],
        target_name=target_name,
        description=description,
    )


def load_communities_and_crime(data_dir: str | Path) -> DatasetTask:
    base = Path(data_dir) / "communities_and_crime"
    names_path = base / "communities.names"
    data_path = base / "communities.data"

    names: list[str] = []
    for line in names_path.read_text(errors="ignore").splitlines():
        match = re.match(r"@attribute\s+(\S+)", line)
        if match:
            names.append(match.group(1))

    df = pd.read_csv(data_path, header=None, names=names, na_values="?")
    target = "ViolentCrimesPerPop"
    non_predictive = ["state", "county", "community", "communityname", "fold"]

    y = pd.to_numeric(df[target], errors="coerce")
    X = df.drop(columns=non_predictive + [target], errors="ignore")
    X = X.apply(pd.to_numeric, errors="coerce")

    keep = y.notna()
    return DatasetTask(
        name="communities_crime",
        problem_type="regression",
        X=X.loc[keep].reset_index(drop=True),
        y=y.loc[keep].reset_index(drop=True),
        categorical_features=[],
        target_name=target,
        description="UCI Communities and Crime: predict normalized violent crime rate.",
    )


def load_lending_club(
    data_dir: str | Path,
    per_class: int = 50_000,
    random_state: int = 15,
) -> DatasetTask:
    base = Path(data_dir) / "lending_club_loan"
    accepted_path = base / "accepted_2007_to_2018Q4.csv.gz"
    if not accepted_path.exists():
        accepted_path = base / "accepted_2007_to_2018q4.csv" / "accepted_2007_to_2018Q4.csv"

    requested_cols = [
        "loan_status",
        "loan_amnt",
        "term",
        "int_rate",
        "installment",
        "grade",
        "sub_grade",
        "emp_length",
        "home_ownership",
        "annual_inc",
        "verification_status",
        "purpose",
        "addr_state",
        "dti",
        "delinq_2yrs",
        "earliest_cr_line",
        "fico_range_low",
        "fico_range_high",
        "inq_last_6mths",
        "open_acc",
        "pub_rec",
        "revol_bal",
        "revol_util",
        "total_acc",
        "initial_list_status",
        "application_type",
        "mort_acc",
        "pub_rec_bankruptcies",
        "tot_cur_bal",
        "total_rev_hi_lim",
    ]
    usecols = _existing_columns(accepted_path, requested_cols)
    status_map = {"Fully Paid": 0, "Charged Off": 1}

    frames: list[pd.DataFrame] = []
    counts = {0: 0, 1: 0}
    compression = "gzip" if accepted_path.suffix == ".gz" else None
    for chunk in pd.read_csv(
        accepted_path,
        usecols=usecols,
        chunksize=200_000,
        compression=compression,
        low_memory=False,
    ):
        chunk = chunk[chunk["loan_status"].isin(status_map)].copy()
        if chunk.empty:
            continue
        chunk["target_default"] = chunk["loan_status"].map(status_map).astype(int)
        frames.append(chunk)
        value_counts = chunk["target_default"].value_counts()
        for klass in counts:
            counts[klass] += int(value_counts.get(klass, 0))
        if all(counts[klass] >= per_class for klass in counts):
            break

    if not frames:
        raise ValueError("No Fully Paid or Charged Off rows found in Lending Club data.")

    df = pd.concat(frames, ignore_index=True)
    sampled = []
    for klass in [0, 1]:
        group = df[df["target_default"] == klass]
        n = min(per_class, len(group))
        sampled.append(group.sample(n=n, random_state=random_state))
    df = pd.concat(sampled, ignore_index=True).sample(frac=1, random_state=random_state)

    df = _clean_percent_columns(df, ["int_rate", "revol_util"])
    if "earliest_cr_line" in df.columns:
        dates = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
        df["earliest_cr_line_year"] = dates.dt.year
        df = df.drop(columns=["earliest_cr_line"])

    y = df["target_default"].astype(int).reset_index(drop=True)
    X = df.drop(columns=["loan_status", "target_default"], errors="ignore").reset_index(drop=True)

    categorical = [
        "term",
        "grade",
        "sub_grade",
        "emp_length",
        "home_ownership",
        "verification_status",
        "purpose",
        "addr_state",
        "initial_list_status",
        "application_type",
    ]
    categorical = [col for col in categorical if col in X.columns]

    return DatasetTask(
        name="lending_club",
        problem_type="classification",
        X=X,
        y=y,
        categorical_features=categorical,
        target_name="target_default",
        description="Lending Club accepted loans: classify Charged Off vs Fully Paid.",
    )


def load_nhanes_anemia(data_dir: str | Path) -> DatasetTask:
    base = Path(data_dir) / "national_health"

    demo_cols = [
        "SEQN",
        "RIAGENDR",
        "RIDAGEYR",
        "RIDRETH1",
        "RIDRETH3",
        "DMDEDUC2",
        "DMDMARTL",
        "DMDHHSIZ",
        "INDHHIN2",
        "INDFMIN2",
        "INDFMPIR",
    ]
    lab_cols = ["SEQN", "LBXHGB"]
    diet_cols = [
        "SEQN",
        "DR1TKCAL",
        "DR1TPROT",
        "DR1TCARB",
        "DR1TSUGR",
        "DR1TFIBE",
        "DR1TTFAT",
        "DR1TIRON",
        "DR1TZINC",
        "DR1TFOLA",
        "DR1TVB12",
        "DR1TVC",
        "DR1TVD",
        "DR1TCALC",
        "DR1TPHOS",
        "DR1TMAGN",
        "DR1TSODI",
        "DR1TPOTA",
    ]
    exam_cols = [
        "SEQN",
        "BMXWT",
        "BMXHT",
        "BMXBMI",
        "BMXWAIST",
        "BPXPLS",
        "BPXSY1",
        "BPXDI1",
        "BPXSY2",
        "BPXDI2",
        "BPXSY3",
        "BPXDI3",
    ]
    questionnaire_cols = [
        "SEQN",
        "HUQ010",
        "BPQ020",
        "DIQ010",
        "DBQ700",
        "SMQ020",
        "ALQ101",
        "MCQ010",
        "MCQ053",
        "MCQ080",
        "MCQ160A",
        "MCQ160B",
        "MCQ160C",
        "MCQ160D",
        "MCQ160E",
        "MCQ160F",
        "MCQ160G",
        "MCQ220",
        "DPQ010",
        "DPQ020",
        "DPQ030",
        "DPQ040",
        "DPQ050",
        "DPQ060",
        "DPQ070",
        "DPQ080",
        "DPQ090",
    ]

    demo = pd.read_csv(base / "demographic.csv", usecols=_existing_columns(base / "demographic.csv", demo_cols))
    labs = pd.read_csv(base / "labs.csv", usecols=_existing_columns(base / "labs.csv", lab_cols))
    diet = pd.read_csv(base / "diet.csv", usecols=_existing_columns(base / "diet.csv", diet_cols))
    exam = pd.read_csv(base / "examination.csv", usecols=_existing_columns(base / "examination.csv", exam_cols))
    quest = pd.read_csv(
        base / "questionnaire.csv",
        usecols=_existing_columns(base / "questionnaire.csv", questionnaire_cols),
        low_memory=False,
    )

    df = demo.merge(labs, on="SEQN", how="inner")
    for extra in [diet, exam, quest]:
        df = df.merge(extra, on="SEQN", how="left")

    df = df[df["RIDAGEYR"] >= 18].copy()
    df = df[df["LBXHGB"].notna() & df["RIAGENDR"].isin([1, 2])].copy()
    male_anemia = (df["RIAGENDR"] == 1) & (df["LBXHGB"] < 13.0)
    female_anemia = (df["RIAGENDR"] == 2) & (df["LBXHGB"] < 12.0)
    df["target_anemia"] = (male_anemia | female_anemia).astype(int)

    y = df["target_anemia"].astype(int).reset_index(drop=True)
    X = df.drop(columns=["SEQN", "LBXHGB", "target_anemia"], errors="ignore").reset_index(drop=True)

    categorical = [
        "RIAGENDR",
        "RIDRETH1",
        "RIDRETH3",
        "DMDEDUC2",
        "DMDMARTL",
        "INDHHIN2",
        "INDFMIN2",
        "HUQ010",
        "BPQ020",
        "DIQ010",
        "DBQ700",
        "SMQ020",
        "ALQ101",
        "MCQ010",
        "MCQ053",
        "MCQ080",
        "MCQ160A",
        "MCQ160B",
        "MCQ160C",
        "MCQ160D",
        "MCQ160E",
        "MCQ160F",
        "MCQ160G",
        "MCQ220",
    ]
    categorical = [col for col in categorical if col in X.columns]

    return DatasetTask(
        name="nhanes_anemia",
        problem_type="classification",
        X=X,
        y=y,
        categorical_features=categorical,
        target_name="target_anemia",
        description="NHANES adults: classify anemia risk without using hemoglobin as a feature.",
    )


def load_miniboone(data_dir: str | Path) -> DatasetTask:
    return load_generic_outcome_classification(
        data_dir=data_dir,
        folder="miniboone",
        dataset_name="miniboone",
        description="MiniBooNE particle identification: classify signal vs background.",
    )


def load_diabetes(data_dir: str | Path) -> DatasetTask:
    path = Path(data_dir) / "diabetes" / "diabetes.csv"
    df = pd.read_csv(path)
    if "Outcome" not in df.columns:
        raise ValueError(f"Expected target column 'Outcome' in {path}")

    y = pd.to_numeric(df["Outcome"], errors="coerce")
    X = df.drop(columns=["Outcome"]).apply(pd.to_numeric, errors="coerce")
    keep = y.notna()
    y = y.loc[keep]
    X = X.loc[keep]

    # This benchmark ships with labels {0, 1, 2}; map nonzero outcomes to the positive class
    # so it fits the current binary-classification evaluation pipeline.
    y = (y > 0).astype(int).reset_index(drop=True)
    X = X.reset_index(drop=True)

    return DatasetTask(
        name="diabetes",
        problem_type="classification",
        X=X,
        y=y,
        categorical_features=[],
        target_name="Outcome",
        description="Diabetes benchmark recast to binary classification by mapping nonzero outcomes to 1.",
    )


def load_spam(data_dir: str | Path) -> DatasetTask:
    return load_generic_outcome_classification(
        data_dir=data_dir,
        folder="spam",
        dataset_name="spam",
        description="Spam email classification benchmark with numeric frequency features.",
    )


def load_dataset(
    name: str,
    data_dir: str | Path = "data",
    lending_per_class: int = 50_000,
    random_state: int = 15,
) -> DatasetTask:
    normalized = name.lower().replace("-", "_")
    if normalized in {"communities", "communities_crime", "crime"}:
        return load_communities_and_crime(data_dir)
    if normalized in {"lending", "lending_club"}:
        return load_lending_club(data_dir, per_class=lending_per_class, random_state=random_state)
    if normalized in {"nhanes", "national_health", "anemia", "nhanes_anemia"}:
        return load_nhanes_anemia(data_dir)
    if normalized in {"miniboone", "mini_boone"}:
        return load_miniboone(data_dir)
    if normalized in {"diabetes"}:
        return load_diabetes(data_dir)
    if normalized in {"spam"}:
        return load_spam(data_dir)
    raise ValueError(f"Unknown dataset: {name}")
