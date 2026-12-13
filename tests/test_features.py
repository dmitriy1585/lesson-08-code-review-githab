"""Тесты построения признаков."""

from __future__ import annotations

import pandas as pd

from src.features import add_time_features


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fare_amount": [10.0, 20.0],
            "pickup_datetime": [
                "2015-05-07 19:52:06 UTC",
                "2015-05-08 08:15:00 UTC",
            ],
        }
    )


def test_add_time_features_columns() -> None:
    result = add_time_features(_sample_df())
    assert "hour" in result.columns
    assert "day_of_week" in result.columns
    assert "pickup_datetime" not in result.columns


def test_add_time_features_values() -> None:
    result = add_time_features(_sample_df())
    assert list(result["hour"]) == [19, 8]
    # 2015-05-07 — четверг (3), 2015-05-08 — пятница (4).
    assert list(result["day_of_week"]) == [3, 4]


def test_add_time_features_does_not_mutate_input() -> None:
    original = _sample_df()
    add_time_features(original)
    assert "hour" not in original.columns
    assert "pickup_datetime" in original.columns
