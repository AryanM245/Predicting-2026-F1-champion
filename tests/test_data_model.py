from __future__ import annotations

import unittest
from unittest.mock import patch

from f1champion.data import DatasetBuildConfig, build_historical_dataset
from f1champion.model import train_model


def _fake_payload(year: int, champ: str, runner: str) -> dict:
    return {
        "MRData": {
            "StandingsTable": {
                "StandingsLists": [
                    {
                        "DriverStandings": [
                            {
                                "position": "1",
                                "points": "300",
                                "wins": "10",
                                "Driver": {"driverId": champ, "givenName": "A", "familyName": champ},
                                "Constructors": [{"constructorId": "team-a"}],
                            },
                            {
                                "position": "2",
                                "points": "250",
                                "wins": "4",
                                "Driver": {"driverId": runner, "givenName": "B", "familyName": runner},
                                "Constructors": [{"constructorId": "team-b"}],
                            },
                        ]
                    }
                ]
            }
        }
    }


class _Response:
    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class PipelineTests(unittest.TestCase):
    @patch("f1champion.data.requests.get")
    def test_dataset_and_train(self, mock_get):
        mapping = {
            2022: _fake_payload(2022, "max_verstappen", "charles_leclerc"),
            2023: _fake_payload(2023, "charles_leclerc", "max_verstappen"),
            2024: _fake_payload(2024, "max_verstappen", "charles_leclerc"),
            2025: _fake_payload(2025, "charles_leclerc", "max_verstappen"),
        }

        def fake_get(url, timeout):
            year = int(url.strip("/").split("/")[-2])
            return _Response(mapping[year])

        mock_get.side_effect = fake_get

        dataset = build_historical_dataset(DatasetBuildConfig(start_year=2022, end_year=2025))
        self.assertIn("is_next_year_champion", dataset.columns)
        self.assertGreater(dataset["is_next_year_champion"].sum(), 0)

        result = train_model(dataset)
        self.assertGreaterEqual(result.roc_auc, 0.0)


if __name__ == "__main__":
    unittest.main()
