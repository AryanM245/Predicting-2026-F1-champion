from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

ERGAST_BASE_URL = "https://ergast.com/api/f1"


@dataclass(frozen=True)
class DatasetBuildConfig:
    start_year: int = 2000
    end_year: int = 2025


def _driver_standings_for_year(year: int) -> pd.DataFrame:
    """Fetch final driver standings from Ergast for a given year."""
    response = requests.get(f"{ERGAST_BASE_URL}/{year}/driverStandings.json", timeout=30)
    response.raise_for_status()
    data = response.json()
    standings_lists = data["MRData"]["StandingsTable"]["StandingsLists"]
    if not standings_lists:
        return pd.DataFrame()

    standings = standings_lists[0]["DriverStandings"]
    rows = []
    for row in standings:
        driver = row["Driver"]
        constructors = row.get("Constructors", [])
        rows.append(
            {
                "season": year,
                "driver_id": driver["driverId"],
                "driver_name": f"{driver['givenName']} {driver['familyName']}",
                "position": int(row["position"]),
                "points": float(row["points"]),
                "wins": int(row["wins"]),
                "constructor": constructors[0]["constructorId"] if constructors else "unknown",
            }
        )

    return pd.DataFrame(rows)


def build_historical_dataset(config: DatasetBuildConfig) -> pd.DataFrame:
    """Build a supervised learning dataset from historical standings.

    Each row describes a driver in season N and the target indicates whether that
    driver becomes champion in season N+1.
    """
    per_year = []
    for year in range(config.start_year, config.end_year + 1):
        year_df = _driver_standings_for_year(year)
        if not year_df.empty:
            per_year.append(year_df)

    if len(per_year) < 2:
        raise ValueError("Not enough seasons fetched to create a training set.")

    standings = pd.concat(per_year, ignore_index=True)
    standings = standings.sort_values(["season", "position"]).reset_index(drop=True)

    champions = standings[standings["position"] == 1][["season", "driver_id"]].rename(
        columns={"driver_id": "champion_driver_id"}
    )
    champions["next_season"] = champions["season"] - 1

    features = standings.merge(
        champions[["next_season", "champion_driver_id"]],
        how="left",
        left_on="season",
        right_on="next_season",
    )

    features["is_next_year_champion"] = (
        features["driver_id"] == features["champion_driver_id"]
    ).astype(int)
    features["points_per_win"] = features["points"] / features["wins"].replace(0, 1)
    features["top3_last_season"] = (features["position"] <= 3).astype(int)

    return features[
        [
            "season",
            "driver_id",
            "driver_name",
            "constructor",
            "position",
            "points",
            "wins",
            "points_per_win",
            "top3_last_season",
            "is_next_year_champion",
        ]
    ]


def latest_season_features(dataset: pd.DataFrame, latest_year: int) -> pd.DataFrame:
    season_rows = dataset[dataset["season"] == latest_year].copy()
    if season_rows.empty:
        raise ValueError(f"No rows found for season {latest_year}.")
    return season_rows


def save_dataset(dataset: pd.DataFrame, output_path: str | Path) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)


def load_dataset(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)
