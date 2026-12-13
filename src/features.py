"""Построение признаков для модели предсказания стоимости поездки."""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

DATETIME_COLUMN = "pickup_datetime"


def add_time_features(
    df: pd.DataFrame, datetime_column: str = DATETIME_COLUMN
) -> pd.DataFrame:
    """Добавляет признаки времени и убирает исходную колонку с датой.

    Функция не мутирует входной датафрейм: работа ведётся с копией.

    Args:
        df: Датафрейм с колонкой с датой/временем.
        datetime_column: Имя колонки с датой и временем.

    Returns:
        Новый датафрейм с колонками ``hour`` и ``day_of_week``
        без исходной колонки с датой.

    Raises:
        KeyError: Если в датафрейме нет колонки с датой.

    """
    df = df.copy()

    df[datetime_column] = pd.to_datetime(df[datetime_column], utc=True)
    df["hour"] = df[datetime_column].dt.hour
    df["day_of_week"] = df[datetime_column].dt.day_of_week

    return df.drop(datetime_column, axis=1)


class TimeFeaturesTransformer(BaseEstimator, TransformerMixin):
    """sklearn-совместимый трансформер признаков времени.

    Позволяет включить построение признаков в ``Pipeline`` и сохранять
    его вместе с моделью — так предобработка на инференсе гарантированно
    совпадает с обучением (нет training/serving skew).

    Args:
        datetime_column: Имя колонки с датой и временем.

    """

    def __init__(self, datetime_column: str = DATETIME_COLUMN) -> None:
        """Сохраняет имя колонки с датой.

        Args:
            datetime_column: Имя колонки с датой и временем.

        """
        self.datetime_column = datetime_column

    def fit(
        self, X: pd.DataFrame, y: pd.Series | None = None
    ) -> TimeFeaturesTransformer:
        """Ничего не обучает; возвращает сам трансформер.

        Args:
            X: Матрица признаков.
            y: Целевая переменная (не используется).

        Returns:
            Сам трансформер (self).

        """
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Добавляет признаки времени.

        Args:
            X: Матрица признаков с колонкой с датой.

        Returns:
            Матрица признаков с добавленными ``hour`` и ``day_of_week``.

        """
        return add_time_features(X, self.datetime_column)
