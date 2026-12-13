"""Загрузка, валидация и разбиение данных о поездках такси."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DataConfig

logger = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Ошибка валидации данных: структура или значения недопустимы."""


def load_data(path: str | Path, config: DataConfig | None = None) -> pd.DataFrame:
    """Загружает датасет из CSV и удаляет служебные колонки.

    Args:
        path: Путь к CSV-файлу с данными.
        config: Конфигурация данных; по умолчанию ``DataConfig()``.

    Returns:
        Датафрейм с признаками и целевой переменной.

    Raises:
        FileNotFoundError: Если файл по указанному пути не найден.
        DataValidationError: Если датафрейм пуст или в нём нет целевой колонки.

    """
    config = config or DataConfig()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл с данными не найден: {path}")

    data = pd.read_csv(path)

    # Убираем служебный индекс и идентификатор поездки — это не признаки.
    drop_columns = [c for c in config.drop_columns if c in data.columns]
    data = data.drop(columns=drop_columns)

    if data.empty:
        raise DataValidationError(f"Датасет пуст: {path}")
    if config.target_column not in data.columns:
        raise DataValidationError(
            f"В данных нет целевой колонки '{config.target_column}': "
            f"{list(data.columns)}"
        )

    logger.info("Загружено %d строк, %d колонок", len(data), data.shape[1])
    return data


def clean_data(data: pd.DataFrame, config: DataConfig | None = None) -> pd.DataFrame:
    """Очищает данные от пропусков и аномальных координат.

    Args:
        data: Исходный датафрейм.
        config: Конфигурация данных; по умолчанию ``DataConfig()``.

    Returns:
        Очищенный датафрейм без пропусков и выбросов по координатам.

    """
    config = config or DataConfig()
    before = len(data)

    # Обработка пропусков: удаляем строки с пропусками в признаках/таргете.
    data = data.dropna()

    # Обработка аномалий координат: оставляем точки в пределах NYC.
    mask = pd.Series(True, index=data.index)
    for column in config.latitude_columns:
        if column in data.columns:
            mask &= data[column].between(config.min_latitude, config.max_latitude)
    for column in config.longitude_columns:
        if column in data.columns:
            mask &= data[column].between(config.min_longitude, config.max_longitude)
    data = data.loc[mask]

    # Аномальные тарифы: отсекаем значения вне допустимого диапазона
    # (отрицательные/нулевые и экстремальные выбросы).
    if config.target_column in data.columns:
        data = data.loc[
            data[config.target_column].between(
                config.min_fare_amount,
                config.max_fare_amount,
                inclusive="right",
            )
        ]

    logger.info("Очистка данных: %d -> %d строк", before, len(data))
    return data


def validate_data(data: pd.DataFrame, config: DataConfig | None = None) -> None:
    """Проверяет, что датафрейм пригоден для обучения.

    Args:
        data: Датафрейм для проверки.
        config: Конфигурация данных; по умолчанию ``DataConfig()``.

    Raises:
        DataValidationError: Если данные пусты, содержат пропуски
            или целевую переменную.

    """
    config = config or DataConfig()
    if data.empty:
        raise DataValidationError("Датасет пуст после очистки")
    if data.isna().any().any():
        raise DataValidationError("В данных остались пропущенные значения")
    if config.target_column not in data.columns:
        raise DataValidationError(
            f"Отсутствует целевая колонка '{config.target_column}'"
        )


def split_data(
    data: pd.DataFrame, config: DataConfig | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Разбивает данные на обучающую и тестовую выборки.

    Args:
        data: Очищенный датафрейм.
        config: Конфигурация данных; по умолчанию ``DataConfig()``.

    Returns:
        Кортеж ``(X_train, X_test, y_train, y_test)``.

    """
    config = config or DataConfig()
    features = data.drop(config.target_column, axis=1)
    target = data[config.target_column]
    return train_test_split(
        features,
        target,
        test_size=config.test_size,
        random_state=config.random_state,
    )
