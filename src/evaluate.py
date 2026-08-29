"""Evaluation helpers for regression experiments."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Return the three baseline metrics in the target's euro scale."""
    return {
        "mae_eur": float(mean_absolute_error(y_true, y_pred)),
        "rmse_eur": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def save_actual_vs_predicted(y_true, y_pred, output_path: str | Path) -> None:
    """Save a compact diagnostic scatter plot."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    actual = pd.Series(y_true).reset_index(drop=True)
    predicted = pd.Series(y_pred).reset_index(drop=True)
    limit = max(actual.max(), predicted.max())
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(actual, predicted, alpha=0.7)
    ax.plot([0, limit], [0, limit], linestyle="--", color="black", linewidth=1)
    ax.set(xlabel="Actual market value (EUR)", ylabel="Predicted market value (EUR)")
    ax.set_title("Linear regression: actual vs predicted")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

