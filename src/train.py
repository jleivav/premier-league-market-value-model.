"""Train and evaluate the V1 linear regression baseline."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.evaluate import regression_metrics, save_actual_vs_predicted
from src.features import FEATURES, TARGET, build_preprocessor


def train_baseline(
    data: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[Pipeline, dict[str, float], pd.DataFrame]:
    """Split data, fit the full pipeline and return test predictions."""
    missing = set(FEATURES + [TARGET]) - set(data.columns)
    if missing:
        raise ValueError(f"Processed data is missing columns: {sorted(missing)}")
    if len(data) < 10:
        raise ValueError("At least 10 player rows are required for a meaningful split.")

    train, test = train_test_split(
        data, test_size=test_size, random_state=random_state
    )
    model = Pipeline(
        steps=[("preprocess", build_preprocessor()), ("model", LinearRegression())]
    )
    model.fit(train[FEATURES], train[TARGET])
    predicted = model.predict(test[FEATURES])
    metrics = regression_metrics(test[TARGET], predicted)
    predictions = pd.DataFrame(
        {
            "player_id": test["player_id"].to_numpy() if "player_id" in test else test.index,
            "actual_market_value_eur": test[TARGET].to_numpy(),
            "predicted_market_value_eur": predicted,
        }
    )
    return model, metrics, predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/model_data.csv")
    parser.add_argument("--model-output", default="models/linear_regression.joblib")
    parser.add_argument("--metrics-output", default="reports/metrics.json")
    parser.add_argument("--predictions-output", default="reports/predictions.csv")
    parser.add_argument("--figure-output", default="reports/figures/actual_vs_predicted.png")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Missing {data_path}. Run `python -m src.preprocess` first."
        )
    model, metrics, predictions = train_baseline(
        pd.read_csv(data_path), args.test_size, args.random_state
    )
    for output in [args.model_output, args.metrics_output, args.predictions_output]:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_output)
    Path(args.metrics_output).write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    predictions.to_csv(args.predictions_output, index=False)
    save_actual_vs_predicted(
        predictions["actual_market_value_eur"],
        predictions["predicted_market_value_eur"],
        args.figure_output,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

