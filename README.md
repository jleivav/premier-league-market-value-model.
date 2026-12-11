# Premier League Market Value Model

> **Can football performance statistics explain and predict Premier League players' market values?**

This personal data mining project builds a reproducible baseline for estimating a player's Transfermarkt market value from Premier League performance data. It is deliberately small and interpretable: the first version focuses on a clean player-level dataset and a linear regression baseline rather than treating a complex model as the objective.

The target is an **estimated market value**, not a player's true price or a transfer-fee prediction.

## Tech stack

Python, pandas, scikit-learn, joblib, and Jupyter notebooks.

## Features

### V1 pipeline

1. Load and validate the public Transfermarkt CSV files.
2. Select Premier League (`GB1`) appearances from one season.
3. Aggregate match appearances to one row per player.
4. Derive age at a fixed reference date and select the latest valuation available on or before that date.
5. Remove incomplete and duplicate records and write a model-ready CSV.
6. Split the data reproducibly, one-hot encode position, train a linear regression baseline, and report MAE, RMSE and R².

V1 predictors are `age`, `goals`, `assists`, `minutes_played`, and `position`. The target is `market_value_eur`.

## Quick start

### Data

Download the CSV version of the public [Transfermarkt datasets repository](https://github.com/dcaribou/transfermarkt-datasets) and place these files in `data/raw/`:

- `players.csv`: `player_id`, `date_of_birth`, `position`
- `appearances.csv`: `game_id`, `player_id`, `goals`, `assists`, `minutes_played`
- `player_valuations.csv`: `player_id`, `date`, `market_value_in_eur`
- `games.csv`: `game_id`, `competition_id`, `season`, `date`

Only the listed columns are required; additional source columns are ignored. Raw data is intentionally excluded from Git because of its size and independent update cycle. Record the dataset version or download date in your own experiment notes when producing results.

### Setup and usage

From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.preprocess --season 2023 --reference-date 2024-06-30
python -m src.train
```

The first command creates `data/processed/model_data.csv`. The second writes:

- `models/linear_regression.joblib`
- `reports/metrics.json`
- `reports/predictions.csv`
- `reports/figures/actual_vs_predicted.png`

CLI paths and split settings can be changed with `python -m src.preprocess --help` and `python -m src.train --help`.

## Project structure

```text
data/raw/             Source CSV files (not committed)
data/processed/       Model-ready data (not committed)
models/               Serialized fitted pipelines (not committed)
notebooks/01_eda.ipynb
reports/figures/      Generated plots (not committed)
src/load_data.py      Loading and schema validation
src/preprocess.py     Filtering, aggregation and dataset construction
src/features.py       Feature definitions and sklearn preprocessing
src/train.py          Train/test split, training and artifact output
src/evaluate.py       Regression metrics and diagnostic plot
```

## Methodological choices

- A valuation must be dated on or before the reference date, which prevents future target information from entering the dataset.
- Age is also calculated at that same fixed date.
- Position encoding is fitted only on the training split through a scikit-learn `Pipeline` and `ColumnTransformer`.
- A fixed `random_state` makes the baseline repeatable.
- Players without a valid birth date, position, performance value, or prior market valuation are excluded and the resulting player IDs must be unique.

## Limitations

Transfermarkt values are community-informed estimates. They are affected by information absent from this V1: contract length, injuries, reputation, nationality, club strength, transfer demand, and wider market conditions. A random player split also measures interpolation within one season; it does not demonstrate that the model generalizes to future seasons. Linear regression is therefore a transparent benchmark, not a production valuation system.

## Roadmap

- Add goals and assists per 90 minutes, with a sensible minimum-minutes rule.
- Compare Random Forest and Gradient Boosting against the linear baseline.
- Inspect coefficients, permutation importance, residuals and subgroup errors.
- Evaluate with historical/forward season splits.
- Add richer but defensible features without leaking valuation information.
- Build a small Streamlit interface after the modelling workflow is stable.
