# Предсказание стоимости поездки в сервисе такси

ML-пайплайн для предсказания стоимости поездки (`fare_amount`) по координатам,
времени и числу пассажиров. Предобработка признаков и модель
`GradientBoostingRegressor` объединены в единый `sklearn.pipeline.Pipeline`;
гиперпараметры подбираются через `GridSearchCV`.

## Структура проекта

```
.
├── data/uber.csv.dvc      # DVC-метаданные датасета (сам CSV — в DVC)
├── src/
│   ├── config.py          # конфигурация (пути, гиперпараметры, границы)
│   ├── data.py            # загрузка, очистка, валидация, разбиение
│   ├── features.py        # построение признаков + sklearn-трансформер
│   ├── model.py           # Pipeline: tune / fit / predict / score / save
│   ├── metrics.py         # сохранение метрик и параметров эксперимента
│   └── main.py            # точка входа пайплайна
├── tests/                 # pytest-тесты
├── requirements           # рантайм-зависимости (точные версии)
├── requirements-dev       # инструменты разработки (pytest, ruff, dvc)
└── pyproject.toml         # настройки ruff и pytest
```

## Установка

Требуется Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements
pip install -r requirements-dev   # для разработки (тесты, линтер, DVC)
```

## Данные

Датасет версионируется через [DVC](https://dvc.org) и не хранится в git.
Чтобы получить данные после клонирования репозитория:

```bash
dvc pull
```

CSV-файл `data/uber.csv` содержит колонки:

| Колонка            | Тип        | Описание                          |
|--------------------|------------|-----------------------------------|
| `key`              | str        | идентификатор поездки (отбрасывается) |
| `fare_amount`      | float      | стоимость поездки (целевая переменная) |
| `pickup_datetime`  | str (UTC)  | дата и время начала поездки       |
| `pickup_longitude` | float      | долгота начала поездки            |
| `pickup_latitude`  | float      | широта начала поездки             |
| `dropoff_longitude`| float      | долгота конца поездки             |
| `dropoff_latitude` | float      | широта конца поездки              |
| `passenger_count`  | int        | число пассажиров                  |

При очистке удаляются пропуски, координаты вне bounding box NYC
и тарифы вне диапазона `[min_fare_amount, max_fare_amount]` (см. `DataConfig`).

## Запуск

Обучение модели и сохранение артефактов:

```bash
python -m src.main
```

В лог выводится метрика R², а рядом с моделью сохраняются артефакты:

- `artifacts/model.joblib` — обученный пайплайн (предобработка + модель);
- `artifacts/metrics.json` — метрики, гиперпараметры и сведения о данных;
- `artifacts/params.json` — лучшие гиперпараметры.

Пример `artifacts/metrics.json`:

```json
{
  "created_at": "2026-12-13T18:42:48+00:00",
  "metrics": { "r2": 0.7948 },
  "params": { "learning_rate": 0.1, "max_depth": 5, "n_estimators": 200 },
  "dataset": {
    "path": "data/uber.csv",
    "n_samples": 195605,
    "n_features": 6,
    "train_size": 156484,
    "test_size": 39121,
    "test_size_ratio": 0.2,
    "random_state": 42
  }
}
```

## Пример использования из кода

Сохранённый пайплайн принимает «сырые» признаки (с `pickup_datetime`),
поэтому предобработка на инференсе совпадает с обучением:

```python
import pandas as pd
from src.config import ArtifactConfig
from src.model import TaxiFareModel

model = TaxiFareModel.load(ArtifactConfig().model_path)
raw = pd.DataFrame(
    {
        "pickup_longitude": [-73.99],
        "pickup_latitude": [40.74],
        "dropoff_longitude": [-73.98],
        "dropoff_latitude": [40.75],
        "passenger_count": [1],
        "pickup_datetime": ["2015-05-07 19:52:06 UTC"],
    }
)
print(model.predict(raw))
```

## Тесты и линтер

```bash
pytest
ruff check .
```

## Воспроизводимость

- `random_state=42` зафиксирован для разбиения данных, модели и подбора
  гиперпараметров.
- Версии зависимостей зафиксированы в `requirements` / `requirements-dev`.
- Версия данных зафиксирована через DVC (`data/uber.csv.dvc`).
- Метрики сохраняются в `metrics.json` вместе с гиперпараметрами и
  сведениями о данных, на которых они получены.
