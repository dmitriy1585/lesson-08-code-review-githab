"""Построение признаков для модели предсказания стоимости поездки."""

from __future__ import annotations

import pandas as pd

DATETIME_COLUMN = "pickup_datetime"


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет признаки времени и убирает исходную колонку с датой.

    Функция не мутирует входной датафрейм: работа ведётся с копией.

    Args:
        df: Датафрейм с колонкой ``pickup_datetime``.

    Returns:
        Новый датафрейм с колонками ``hour`` и ``day_of_week``
        без исходной ``pickup_datetime``.

    Raises:
        KeyError: Если в датафрейме нет колонки ``pickup_datetime``.

    """
    df = df.copy()

    df[DATETIME_COLUMN] = pd.to_datetime(df[DATETIME_COLUMN], utc=True)
    df["hour"] = df[DATETIME_COLUMN].dt.hour
    df["day_of_week"] = df[DATETIME_COLUMN].dt.day_of_week

    return df.drop(DATETIME_COLUMN, axis=1)
