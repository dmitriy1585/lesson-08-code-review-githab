"""Тесты модели предсказания стоимости поездки."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import ModelConfig
from src.model import TaxiFareModel


@pytest.fixture()
def toy_dataset() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    hours = rng.integers(0, 24, 200)
    features = pd.DataFrame(
        {
            "pickup_longitude": rng.normal(-73.98, 0.01, 200),
            "pickup_latitude": rng.normal(40.75, 0.01, 200),
            "dropoff_longitude": rng.normal(-73.97, 0.01, 200),
            "dropoff_latitude": rng.normal(40.76, 0.01, 200),
            "passenger_count": rng.integers(1, 4, 200),
            "pickup_datetime": pd.to_datetime("2015-05-07")
            + pd.to_timedelta(hours, unit="h"),
        }
    )
    target = pd.Series(hours * 0.5 + 5.0, name="fare_amount")
    return features, target


def test_predict_before_fit_raises() -> None:
    model = TaxiFareModel()
    with pytest.raises(RuntimeError):
        model.predict(pd.DataFrame({"pickup_datetime": ["2015-05-07 10:00"]}))


def test_score_before_fit_raises() -> None:
    model = TaxiFareModel()
    with pytest.raises(RuntimeError):
        model.score(
            pd.DataFrame({"pickup_datetime": ["2015-05-07 10:00"]}),
            pd.Series([1.0]),
        )


def test_fit_and_score(toy_dataset: tuple[pd.DataFrame, pd.Series]) -> None:
    features, target = toy_dataset
    model = TaxiFareModel().fit(features, target)
    score = model.score(features, target)
    assert isinstance(score, float)
    assert score > 0.5


def test_predict_shape(toy_dataset: tuple[pd.DataFrame, pd.Series]) -> None:
    features, target = toy_dataset
    model = TaxiFareModel().fit(features, target)
    predictions = model.predict(features)
    assert predictions.shape == (len(features),)


def test_pipeline_contains_feature_transformer(
    toy_dataset: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Пайплайн включает предобработку признаков, а не только модель."""
    features, target = toy_dataset
    model = TaxiFareModel().fit(features, target)
    assert "features" in model.pipeline.named_steps
    assert "model" in model.pipeline.named_steps


def test_save_and_load(
    toy_dataset: tuple[pd.DataFrame, pd.Series], tmp_path
) -> None:
    features, target = toy_dataset
    model = TaxiFareModel().fit(features, target)
    path = tmp_path / "model.joblib"
    model.save(path)

    loaded = TaxiFareModel.load(path)
    # Загруженный пайплайн принимает те же «сырые» признаки.
    np.testing.assert_allclose(
        loaded.predict(features), model.predict(features)
    )


def test_fit_after_tune_uses_best_params(
    toy_dataset: tuple[pd.DataFrame, pd.Series],
) -> None:
    """Регрессионный тест: fit() не должен выбрасывать параметры из tune()."""
    features, target = toy_dataset
    config = ModelConfig(
        param_grid={"n_estimators": [300], "max_depth": [4]},
        tuning_sample_size=1000,
        cv=2,
    )
    model = TaxiFareModel(config)
    best_params = model.tune(features, target)
    model.fit(features, target)

    actual = model.pipeline.named_steps["model"].get_params()
    for name, value in best_params.items():
        assert actual[name] == value, (
            f"Параметр '{name}' из tune() не применился к модели после fit()"
        )
