"""Тесты сохранения метрик и отчёта эксперимента."""

from __future__ import annotations

import json

from src.metrics import build_metrics_report, save_json


def test_save_json_creates_file(tmp_path) -> None:
    path = tmp_path / "nested" / "metrics.json"
    save_json({"r2": 0.66}, path)
    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8")) == {"r2": 0.66}


def test_build_metrics_report_structure() -> None:
    report = build_metrics_report(
        metrics={"r2": 0.66},
        params={"n_estimators": 100},
        dataset={"path": "data/uber.csv", "n_samples": 100},
    )
    assert report["metrics"] == {"r2": 0.66}
    assert report["params"] == {"n_estimators": 100}
    assert report["dataset"]["path"] == "data/uber.csv"
    assert "created_at" in report
