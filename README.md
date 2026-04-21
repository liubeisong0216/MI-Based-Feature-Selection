# Mutual Information Feature Selection Experiments

This repository contains the code for the final project:

**An Empirical Study of Mutual Information-Based Feature Selection**

## Quick Start

### 1. Download the datasets

Download the compressed dataset bundle from Google Drive:

<https://drive.google.com/file/d/1QM6E5EywSciSs6QCWTuEqnb4W7xpy6DY/view?usp=sharing>

Place the downloaded archive in the project root directory, then extract it so the data lives under:

```text
project_root/data/
```

After extraction, the directory structure should look like this:

```text
Final_Project/
  data/
    communities_and_crime/
    National_Health/
    lending_club_loan/
    miniboone/
    diabetes/
    spam/
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the main experiment

```bash
python3 scripts/run_experiments.py \
  --datasets communities nhanes lending \
  --methods all fscore mi mrmr cmi pid l1 \
  --ks 5 10 20 50 \
  --models linear tree \
  --lending-per-class 50000
```

Available parameters:

- `--data-dir`
  Path to the top-level data directory. Default: `data`.

- `--output-dir`
  Directory where result CSVs and plots will be written. Default: `outputs`.

- `--datasets`
  Which datasets to run.
  Available options:
  `communities`, `nhanes`, `lending`, `miniboone`, `diabetes`, `spam`.

- `--methods`
  Which feature-selection methods to run.
  Available options:
  `all`, `fscore`, `mi`, `mrmr`, `cmi`, `pid`, `l1`, `rfe`.

  Brief meaning:
  - `all`: no feature selection
  - `fscore`: F-test / correlation-style baseline
  - `mi`: mutual information ranking
  - `mrmr`: relevance minus redundancy
  - `cmi`: conditional mutual information selector
  - `pid`: PID-inspired approximation
  - `l1`: sparse linear baseline
  - `rfe`: recursive feature elimination

- `--ks`
  The feature subset sizes to evaluate, such as `5 10 20 50`.

- `--models`
  Which downstream models to train.
  Available options:
  `linear`, `tree`, `gb`.

  Meaning:
  - `linear`: logistic regression for classification, ridge regression for regression
  - `tree`: random forest
  - `gb`: histogram gradient boosting

- `--test-size`
  Fraction of the dataset used as the test split. Default: `0.25`.

- `--random-state`
  Random seed for sampling, splitting, and model initialization. Default: `15`.

- `--lending-per-class`
  Number of `Fully Paid` and `Charged Off` samples to use from Lending Club. Default: `50000`.

- `--max-score-rows`
  Maximum number of rows used inside feature-selection scoring. Default: `20000`.

- `--quick`
  Run a reduced-size version for faster debugging.

- `--quiet`
  Suppress live progress output during the run.

### 4. Summarize results

```bash
python3 scripts/summarize_results.py --output-dir outputs
```

## Datasets

The codebase supports the following datasets:

- `communities_crime`: UCI Communities and Crime regression task.
- `nhanes_anemia`: NHANES adult anemia-risk classification task.
- `lending_club`: Lending Club charged-off vs fully-paid classification task.
- `miniboone`: MiniBooNE signal-vs-background classification.
- `diabetes`: diabetes benchmark recast to binary classification.
- `spam`: spam email classification benchmark.

### Communities and Crime

Target:

```text
ViolentCrimesPerPop
```

Non-predictive fields such as state, county, community id, community name, and fold are removed.
Missing values marked as `?` are converted to `NaN` and imputed during preprocessing.

### Lending Club

Target:

```text
Fully Paid -> 0
Charged Off -> 1
```

The loader intentionally uses application-time features and excludes post-outcome leakage fields
such as total payments, recoveries, settlement status, and later FICO values.

### NHANES Anemia

The target is generated for adults from hemoglobin thresholds:

```text
male:   Hemoglobin < 13.0
female: Hemoglobin < 12.0
```

Hemoglobin and direct complete-blood-count leakage features are not used as predictors. The features
come from demographics, diet, examination, and questionnaire files.

### MiniBooNE

Target:

```text
Outcome
```

A dense numeric binary classification benchmark for signal-vs-background particle identification.

### Diabetes

Target:

```text
Outcome
```

A preprocessed numeric benchmark whose labels are recast to binary classification by mapping nonzero outcomes to the positive class.

### Spam

Target:

```text
Outcome
```

A spam email classification benchmark using numeric frequency-derived features.

## Main Experiment Parameters

The main entrypoint is:

```bash
python3 scripts/run_experiments.py
```

## Outputs

Results are written to `outputs/` by default:

- `results.csv`: metrics, runtime, selected feature count, redundancy.
- `selected_features.csv`: selected feature names and ranks.
- `plots/`: performance, redundancy, and runtime figures.
- `summary_best_by_dataset_model.csv`: best result per dataset and model.
- `summary_top_features.csv`: top selected features for reporting.

## Notes on CMI and PID

`cmi` is implemented as a practical greedy conditional-information selector using discretized one-dimensional conditional mutual information terms.

`pid` is implemented as a PID-inspired approximation, not a full formal PID decomposition such as BROJA or Williams-Beer. It uses the sign of interaction information to separate approximate redundancy and synergy in order to produce a stable benchmark within the project scope.
