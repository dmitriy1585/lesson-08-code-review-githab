"""Точка входа ML-пайплайна предсказания стоимости поездки такси.

Загружает данные, строит признаки, подбирает гиперпараметры,
обучает модель, оценивает качество и сохраняет модель с метриками.
"""

from __future__ import annotations

import logging

from src.config import (
    PROJECT_ROOT,
    ArtifactConfig,
    DataConfig,
    ModelConfig,
)
from src.data import clean_data, load_data, split_data, validate_data
from src.features import add_time_features
from src.metrics import build_metrics_report, save_json
from src.model import TaxiFareModel

logger = logging.getLogger(__name__)


def run_pipeline(
    data_config: DataConfig | None = None,
    model_config: ModelConfig | None = None,
    artifact_config: ArtifactConfig | None = None,
) -> dict:
    """Выполняет полный цикл обучения и сохранения артефактов.

    Args:
        data_config: Конфигурация данных.
        model_config: Конфигурация модели.
        artifact_config: Конфигурация путей артефактов.

    Returns:
        Отчёт с метриками, параметрами и сведениями о данных.

    """
    data_config = data_config or DataConfig()
    model_config = model_config or ModelConfig()
    artifact_config = artifact_config or ArtifactConfig()

    # 1. Загрузка, очистка и валидация данных.
    raw_data = load_data(data_config.data_path, data_config)
    clean = clean_data(raw_data, data_config)
    validate_data(clean, data_config)

    # 2. Построение признаков.
    processed_data = add_time_features(clean)

    # 3. Разбиение на выборки.
    X_train, X_test, y_train, y_test = split_data(processed_data, data_config)

    # 4. Подбор гиперпараметров и обучение.
    model = TaxiFareModel(model_config)
    best_params = model.tune(X_train, y_train)
    model.fit(X_train, y_train)

    # 5. Оценка качества.
    r2 = model.score(X_test, y_test)
    metrics = {"r2": r2}

    # 6. Сохранение модели и метрик рядом с ней.
    model.save(artifact_config.model_path)
    try:
        dataset_path = str(
            data_config.data_path.relative_to(PROJECT_ROOT)
        )
    except ValueError:
        dataset_path = str(data_config.data_path)
    report = build_metrics_report(
        metrics=metrics,
        params=best_params,
        dataset={
            "path": dataset_path,
            "n_samples": len(processed_data),
            "n_features": X_train.shape[1],
            "train_size": len(X_train),
            "test_size": len(X_test),
            "test_size_ratio": data_config.test_size,
            "random_state": data_config.random_state,
        },
    )
    save_json(report, artifact_config.metrics_path)
    save_json(best_params, artifact_config.params_path)

    logger.info("R² на тестовой выборке: %.4f", r2)
    print(f"R²: {r2:.4f}")
    return report


def main() -> None:
    """Настраивает логирование и запускает пайплайн."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_pipeline()


if __name__ == "__main__":
    main()
