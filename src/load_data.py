"""Load Transfermarkt CSV files and validate the columns used by V1."""

from pathlib import Path
from typing import Iterable

import pandas as pd


REQUIRED_COLUMNS = {
    "players": {"player_id", "date_of_birth", "position"},
    "appearances": {
        "game_id", "player_id", "goals", "assists", "minutes_played"
    },
    "player_valuations": {"player_id", "date", "market_value_in_eur"},
    "games": {"game_id", "competition_id", "season", "date"},
}


def _read_csv(path: Path, required_columns: Iterable[str]) -> pd.DataFrame:
    """Read a CSV and fail early with a useful schema error."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. See README.md for the required Transfermarkt files."
        )
    frame = pd.read_csv(path, low_memory=False)
    missing = set(required_columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return frame


def load_raw_data(raw_dir: str | Path = "data/raw") -> dict[str, pd.DataFrame]:
    """Load the four source tables required to build the player-level dataset."""
    raw_dir = Path(raw_dir)
    return {
        name: _read_csv(raw_dir / f"{name}.csv", columns)
        for name, columns in REQUIRED_COLUMNS.items()
    }

