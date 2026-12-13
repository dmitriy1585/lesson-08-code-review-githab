"""Тесты загрузки, очистки и валидации данных."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import DataConfig
from src.data import (
    DataValidationError,
    clean_data,
    load_data,
    split_data,
    validate_data,
)

DATA_PATH = "data/uber.csv"


@pytest.fixture(scope="module")
def raw_data() -> pd.DataFrame:
    """Загруженные исходные данные (без служебных колонок)."""
    return load_data(DATA_PATH)


def test_load_data_not_empty(raw_data: pd.DataFrame) -> None:
    assert not raw_data.empty


def test_load_data_drops_service_columns(raw_data: pd.DataFrame) -> None:
    """Служебные колонки индекса и id не должны попадать в признаки."""
    assert "Unnamed: 0" not in raw_data.columns
    assert "key" not in raw_data.columns


def test_load_data_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_data("data/does_not_exist.csv")


def test_clean_data_removes_nan(raw_data: pd.DataFrame) -> None:
    cleaned = clean_data(raw_data)
    assert not cleaned.isna().any().any()


def test_clean_data_removes_coordinate_outliers(raw_data: pd.DataFrame) -> None:
    config = DataConfig()
    cleaned = clean_data(raw_data, config)
    assert cleaned["pickup_latitude"].between(
        config.min_latitude, config.max_latitude
    ).all()
    assert cleaned["dropoff_longitude"].between(
        config.min_longitude, config.max_longitude
    ).all()


def test_clean_data_removes_non_positive_fare(raw_data: pd.DataFrame) -> None:
    cleaned = clean_data(raw_data)
    assert (cleaned["fare_amount"] > 0).all()


def test_clean_data_removes_extreme_fare_outliers(
    raw_data: pd.DataFrame,
) -> None:
    config = DataConfig()
    cleaned = clean_data(raw_data, config)
    assert (
        cleaned["fare_amount"] <= config.max_fare_amount
    ).all()


def test_validate_data_raises_on_nan() -> None:
    bad = pd.DataFrame({"fare_amount": [1.0, None], "hour": [1, 2]})
    with pytest.raises(DataValidationError):
        validate_data(bad)


def test_split_data_shapes_and_reproducibility(raw_data: pd.DataFrame) -> None:
    cleaned = clean_data(raw_data)
    X_train, X_test, y_train, y_test = split_data(cleaned)
    assert len(X_train) + len(X_test) == len(cleaned)
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)
    assert "fare_amount" not in X_train.columns

    # Повторный вызов при фиксированном random_state даёт тот же результат.
    X_train2, _, _, _ = split_data(cleaned)
    assert X_train.equals(X_train2)
