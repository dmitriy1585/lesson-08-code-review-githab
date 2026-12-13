"""Конфигурация ML-пайплайна предсказания стоимости поездки.

Все параметры собраны в одном месте, чтобы эксперименты были
воспроизводимы, а пути и гиперпараметры не были разбросаны по коду.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Корень проекта (папка на уровень выше src/).
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DataConfig:
    """Параметры загрузки и разбиения данных."""

    data_path: Path = PROJECT_ROOT / "data" / "uber.csv"
    target_column: str = "fare_amount"
    test_size: float = 0.2
    random_state: int = 42
    # Служебные колонки, которые не являются признаками.
    drop_columns: tuple[str, ...] = ("Unnamed: 0", "key")
    # Колонки-координаты перечислены явно (а не угадываются по подстроке).
    latitude_columns: tuple[str, ...] = (
        "pickup_latitude",
        "dropoff_latitude",
    )
    longitude_columns: tuple[str, ...] = (
        "pickup_longitude",
        "dropoff_longitude",
    )
    # Границы координат заданы именованными полями (bounding box NYC).
    min_latitude: float = 40.5
    max_latitude: float = 41.0
    min_longitude: float = -74.3
    max_longitude: float = -73.6
    # Границы допустимого тарифа: отсекаем отрицательные/нулевые
    # и экстремально большие выбросы целевой переменной.
    min_fare_amount: float = 0.0
    max_fare_amount: float = 500.0


@dataclass(frozen=True)
class ModelConfig:
    """Гиперпараметры модели и поиска по сетке."""

    # Базовая модель: фиксируем random_state для воспроизводимости.
    random_state: int = 42
    # Сетка гиперпараметров для GridSearchCV (подбираются обоснованно).
    param_grid: dict[str, list] = field(
        default_factory=lambda: {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5],
        }
    )
    # Доля данных, используемая при подборе гиперпараметров
    # (ускорение поиска на большом датасете).
    tuning_sample_size: int = 30000
    cv: int = 3
    scoring: str = "r2"


@dataclass(frozen=True)
class ArtifactConfig:
    """Пути для сохранения модели и метрик."""

    model_dir: Path = PROJECT_ROOT / "artifacts"
    model_filename: str = "model.joblib"
    metrics_filename: str = "metrics.json"
    params_filename: str = "params.json"

    @property
    def model_path(self) -> Path:
        """Полный путь к файлу модели."""
        return self.model_dir / self.model_filename

    @property
    def metrics_path(self) -> Path:
        """Полный путь к файлу с метриками."""
        return self.model_dir / self.metrics_filename

    @property
    def params_path(self) -> Path:
        """Полный путь к файлу с гиперпараметрами."""
        return self.model_dir / self.params_filename
