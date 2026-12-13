"""Сохранение метрик и параметров эксперимента в артефакты."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def save_json(payload: dict[str, Any], path: str | Path) -> None:
    """Сохраняет словарь в JSON-файл.

    Args:
        payload: Данные для сохранения.
        path: Путь к JSON-файлу.

    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, default=str)


def build_metrics_report(
    metrics: dict[str, float],
    params: dict[str, Any],
    dataset: dict[str, Any],
) -> dict[str, Any]:
    """Формирует отчёт с метриками, параметрами и данными эксперимента.

    Args:
        metrics: Словарь метрик (например, ``{"r2": 0.66}``).
        params: Гиперпараметры модели.
        dataset: Сведения о данных (путь, размеры выборок и т. п.).

    Returns:
        Сериализуемый словарь с метаданными эксперимента.

    """
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "params": params,
        "dataset": dataset,
    }
