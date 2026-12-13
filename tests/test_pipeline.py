"""Интеграционный тест полного пайплайна."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from src.config import ArtifactConfig, DataConfig, ModelConfig
from src.main import run_pipeline
from src.model import TaxiFareModel


def test_run_pipeline_smoke(tmp_path: Path) -> None:
    """Пайплайн на маленькой подвыборке создаёт модель и метрики."""
    data_config = replace(DataConfig(), test_size=0.3)
    model_config = replace(
        ModelConfig(),
        param_grid={"n_estimators": [50], "max_depth": [3]},
        tuning_sample_size=2000,
        cv=2,
    )
    artifact_config = ArtifactConfig(model_dir=tmp_path)

    report = run_pipeline(data_config, model_config, artifact_config)

    assert artifact_config.model_path.exists()
    assert artifact_config.metrics_path.exists()

    saved = json.loads(artifact_config.metrics_path.read_text(encoding="utf-8"))
    assert saved["metrics"]["r2"] == report["metrics"]["r2"]
    assert "dataset" in saved
    assert saved["dataset"]["random_state"] == data_config.random_state

    # Сохранённые параметры должны совпадать с обученной моделью.
    loaded = TaxiFareModel.load(artifact_config.model_path)
    actual = loaded.pipeline.named_steps["model"].get_params()
    for name, value in saved["params"].items():
        assert actual[name] == value, (
            f"Сохранённый параметр '{name}' не соответствует модели"
        )

    # Сохранённый пайплайн сам строит признаки из «сырых» данных.
    assert "features" in loaded.pipeline.named_steps
