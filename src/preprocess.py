"""Build one model-ready row per Premier League player."""

import argparse
from pathlib import Path

import pandas as pd

from src.load_data import load_raw_data


def _latest_valuations(
    valuations: pd.DataFrame, reference_date: pd.Timestamp
) -> pd.DataFrame:
    """Select each player's latest known valuation without looking into the future."""
    values = valuations[["player_id", "date", "market_value_in_eur"]].copy()
    values["date"] = pd.to_datetime(values["date"], errors="coerce")
    values["market_value_in_eur"] = pd.to_numeric(
        values["market_value_in_eur"], errors="coerce"
    )
    values = values[
        values["date"].notna()
        & (values["date"] <= reference_date)
        & (values["market_value_in_eur"] > 0)
    ]
    values = values.sort_values("date").drop_duplicates("player_id", keep="last")
    return values.rename(columns={"market_value_in_eur": "market_value_eur"})[
        ["player_id", "market_value_eur"]
    ]


def build_model_dataset(
    tables: dict[str, pd.DataFrame],
    season: int,
    reference_date: str,
    competition_id: str = "GB1",
) -> pd.DataFrame:
    """Join source tables and return validated player-level V1 features."""
    reference = pd.Timestamp(reference_date)
    games = tables["games"][["game_id", "competition_id", "season"]].copy()
    games["season"] = pd.to_numeric(games["season"], errors="coerce")
    game_ids = games.loc[
        (games["competition_id"] == competition_id) & (games["season"] == season),
        "game_id",
    ].drop_duplicates()
    if game_ids.empty:
        raise ValueError(
            f"No games found for competition={competition_id!r}, season={season}."
        )

    appearances = tables["appearances"]
    appearances = appearances[appearances["game_id"].isin(game_ids)].copy()
    for column in ["goals", "assists", "minutes_played"]:
        appearances[column] = pd.to_numeric(appearances[column], errors="coerce")
    appearances = appearances.dropna(
        subset=["player_id", "goals", "assists", "minutes_played"]
    )
    performance = appearances.groupby("player_id", as_index=False).agg(
        goals=("goals", "sum"),
        assists=("assists", "sum"),
        minutes_played=("minutes_played", "sum"),
    )
    performance = performance[performance["minutes_played"] > 0]

    players = tables["players"][["player_id", "date_of_birth", "position"]].copy()
    players["date_of_birth"] = pd.to_datetime(
        players["date_of_birth"], errors="coerce"
    )
    players["age"] = (
        (reference - players["date_of_birth"]).dt.days / 365.2425
    ).round(2)
    players["position"] = players["position"].astype("string").str.strip()

    values = _latest_valuations(tables["player_valuations"], reference)
    dataset = performance.merge(players, on="player_id", how="inner").merge(
        values, on="player_id", how="inner"
    )
    dataset = dataset.dropna(
        subset=["age", "position", "goals", "assists", "minutes_played", "market_value_eur"]
    )
    dataset = dataset[
        dataset["age"].between(15, 50)
        & (dataset["position"] != "")
        & (dataset["market_value_eur"] > 0)
    ].copy()
    if dataset["player_id"].duplicated().any():
        raise ValueError("The processed dataset contains duplicate player_id values.")
    if dataset.empty:
        raise ValueError("No valid player rows remain after preprocessing.")
    return dataset[
        [
            "player_id", "age", "position", "goals", "assists",
            "minutes_played", "market_value_eur",
        ]
    ].sort_values("player_id").reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--output", default="data/processed/model_data.csv")
    parser.add_argument("--season", type=int, default=2023)
    parser.add_argument("--reference-date", default="2024-06-30")
    parser.add_argument("--competition-id", default="GB1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = build_model_dataset(
        load_raw_data(args.raw_dir), args.season, args.reference_date, args.competition_id
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output, index=False)
    print(f"Saved {len(dataset)} player rows to {output}")


if __name__ == "__main__":
    main()

