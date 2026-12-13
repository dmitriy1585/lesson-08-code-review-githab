"""Модель предсказания стоимости поездки такси."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV

from src.config import ModelConfig


class TaxiFareModel:
    """Обёртка над GradientBoostingRegressor.

    Инкапсулирует обучение, подбор гиперпараметров, оценку качества
    и сохранение/загрузку модели.

    Args:
        config: Конфигурация модели; по умолчанию ``ModelConfig()``.

    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        """Инициализирует модель.

        Args:
            config: Конфигурация модели; по умолчанию ``ModelConfig()``.

        """
        self.config = config or ModelConfig()
        self.model: GradientBoostingRegressor | None = None

    def _build_estimator(self) -> GradientBoostingRegressor:
        """Создаёт необученный оценщик с фиксированным random_state."""
        return GradientBoostingRegressor(random_state=self.config.random_state)

    def tune(
        self, X: pd.DataFrame, y: pd.Series, sample_size: int | None = None
    ) -> dict:
        """Подбирает гиперпараметры модели через GridSearchCV.

        Args:
            X: Матрица признаков.
            y: Целевая переменная.
            sample_size: Размер подвыборки для ускорения поиска;
                по умолчанию берётся из конфигурации.

        Returns:
            Словарь лучших найденных гиперпараметров.

        """
        sample_size = sample_size or self.config.tuning_sample_size
        if len(X) > sample_size:
            X = X.sample(n=sample_size, random_state=self.config.random_state)
            y = y.loc[X.index]

        search = GridSearchCV(
            estimator=self._build_estimator(),
            param_grid=self.config.param_grid,
            cv=self.config.cv,
            scoring=self.config.scoring,
            n_jobs=-1,
        )
        search.fit(X, y)
        self.model = search.best_estimator_
        return dict(search.best_params_)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> TaxiFareModel:
        """Обучает модель на переданных данных.

        Args:
            X: Матрица признаков.
            y: Целевая переменная.

        Returns:
            Обученная модель (self).

        """
        self.model = self._build_estimator()
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Возвращает предсказания модели.

        Args:
            X: Матрица признаков.

        Returns:
            Массив предсказанных значений.

        Raises:
            RuntimeError: Если модель ещё не обучена.

        """
        if self.model is None:
            raise RuntimeError("Модель не обучена: сначала вызовите fit/tune")
        return self.model.predict(X)

    def score(self, X: pd.DataFrame, y: pd.Series) -> float:
        """Считает метрику R² на переданных данных.

        Args:
            X: Матрица признаков.
            y: Истинные значения.

        Returns:
            Коэффициент детерминации R².

        Raises:
            RuntimeError: Если модель ещё не обучена.

        """
        if self.model is None:
            raise RuntimeError("Модель не обучена: сначала вызовите fit/tune")
        return float(self.model.score(X, y))

    def save(self, path: str | Path) -> None:
        """Сохраняет модель на диск.

        Args:
            path: Путь для сохранения (joblib).

        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path: str | Path) -> TaxiFareModel:
        """Загружает модель с диска.

        Args:
            path: Путь к сохранённой модели.

        Returns:
            Экземпляр модели с загруженным оценщиком.

        """
        instance = cls()
        instance.model = joblib.load(Path(path))
        return instance
