"""Модель предсказания стоимости поездки такси."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.config import ModelConfig
from src.features import TimeFeaturesTransformer


class TaxiFareModel:
    """Обёртка над ``Pipeline`` из предобработки и регрессора.

    Включает построение признаков времени и ``GradientBoostingRegressor``
    в один ``sklearn``-пайплайн. Сохраняется целиком, поэтому на инференсе
    предобработка гарантированно совпадает с обучением (нет
    training/serving skew).

    Args:
        config: Конфигурация модели; по умолчанию ``ModelConfig()``.

    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        """Инициализирует модель.

        Args:
            config: Конфигурация модели; по умолчанию ``ModelConfig()``.

        """
        self.config = config or ModelConfig()
        self.pipeline: Pipeline | None = None
        self.best_params_: dict = {}

    def _build_pipeline(self, params: dict | None = None) -> Pipeline:
        """Создаёт необученный пайплайн «предобработка + модель».

        Args:
            params: Гиперпараметры регрессора (без префикса ``model__``).

        Returns:
            Необученный ``Pipeline``.

        """
        regressor = GradientBoostingRegressor(
            random_state=self.config.random_state
        )
        if params:
            regressor.set_params(**params)
        return Pipeline(
            steps=[
                ("features", TimeFeaturesTransformer()),
                ("model", regressor),
            ]
        )

    def tune(
        self, X: pd.DataFrame, y: pd.Series, sample_size: int | None = None
    ) -> dict:
        """Подбирает гиперпараметры регрессора через GridSearchCV.

        Найденные параметры сохраняются в ``self.best_params_``, чтобы
        последующий вызов :meth:`fit` обучил модель именно с ними.

        Args:
            X: Матрица признаков (с исходной колонкой даты/времени).
            y: Целевая переменная.
            sample_size: Размер подвыборки для ускорения поиска;
                по умолчанию берётся из конфигурации.

        Returns:
            Словарь лучших найденных гиперпараметров (без префикса).

        """
        sample_size = sample_size or self.config.tuning_sample_size
        if len(X) > sample_size:
            X = X.sample(n=sample_size, random_state=self.config.random_state)
            y = y.loc[X.index]

        # Параметры регрессора в составе пайплайна адресуются через "model__".
        param_grid = {
            f"model__{name}": values
            for name, values in self.config.param_grid.items()
        }
        search = GridSearchCV(
            estimator=self._build_pipeline(),
            param_grid=param_grid,
            cv=self.config.cv,
            scoring=self.config.scoring,
            n_jobs=-1,
        )
        search.fit(X, y)
        self.best_params_ = {
            name.removeprefix("model__"): value
            for name, value in search.best_params_.items()
        }
        self.pipeline = search.best_estimator_
        return self.best_params_

    def fit(self, X: pd.DataFrame, y: pd.Series) -> TaxiFareModel:
        """Обучает пайплайн на переданных данных.

        Если ранее был вызван :meth:`tune`, обучение идёт с найденными
        гиперпараметрами; иначе — с параметрами по умолчанию.

        Args:
            X: Матрица признаков (с исходной колонкой даты/времени).
            y: Целевая переменная.

        Returns:
            Обученная модель (self).

        """
        self.pipeline = self._build_pipeline(self.best_params_ or None)
        self.pipeline.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Возвращает предсказания модели.

        Args:
            X: Матрица признаков (с исходной колонкой даты/времени).

        Returns:
            Массив предсказанных значений.

        Raises:
            RuntimeError: Если модель ещё не обучена.

        """
        if self.pipeline is None:
            raise RuntimeError("Модель не обучена: сначала вызовите fit/tune")
        return self.pipeline.predict(X)

    def score(self, X: pd.DataFrame, y: pd.Series) -> float:
        """Считает метрику R² на переданных данных.

        Args:
            X: Матрица признаков (с исходной колонкой даты/времени).
            y: Истинные значения.

        Returns:
            Коэффициент детерминации R².

        Raises:
            RuntimeError: Если модель ещё не обучена.

        """
        if self.pipeline is None:
            raise RuntimeError("Модель не обучена: сначала вызовите fit/tune")
        return float(self.pipeline.score(X, y))

    def save(self, path: str | Path) -> None:
        """Сохраняет пайплайн целиком на диск.

        Args:
            path: Путь для сохранения (joblib).

        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path: str | Path) -> TaxiFareModel:
        """Загружает пайплайн с диска.

        Args:
            path: Путь к сохранённой модели.

        Returns:
            Экземпляр модели с загруженным пайплайном.

        """
        instance = cls()
        instance.pipeline = joblib.load(Path(path))
        return instance
