# Предсказание стоимости поездки в сервисе такси

ML-пайплайн для предсказания стоимости поездки (`fare_amount`) по координатам,
времени и числу пассажиров. Модель — `GradientBoostingRegressor`
с подбором гиперпараметров через `GridSearchCV`.

## Структура проекта

```
.
├── data/uber.csv          # датасет с поездками
├── src/
│   ├── config.py          # конфигурация (пути, гиперпараметры)
│   ├── data.py            # загрузка, очистка, валидация, разбиение
│   ├── features.py        # построение признаков
│   ├── model.py           # модель: tune / fit / predict / score / save
│   ├── metrics.py         # сохранение метрик и параметров эксперимента
│   └── main.py            # точка входа пайплайна
├── tests/                 # pytest-тесты
├── requirements           # зависимости
└── pyproject.toml         # настройки ruff и pytest
```

## Установка

Требуется Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements
```

## Формат данных

CSV-файл `data/uber.csv` со следующими колонками:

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

## Запуск

Обучение модели и сохранение артефактов:

```bash
python -m src.main
```

В консоль выводится метрика R², а рядом с моделью сохраняются артефакты:

- `artifacts/model.joblib` — обученная модель;
- `artifacts/metrics.json` — метрики, гиперпараметры и сведения о данных;
- `artifacts/params.json` — лучшие гиперпараметры.

Пример `artifacts/metrics.json`:

```json
{
  "created_at": "2026-12-13T18:30:00+00:00",
  "metrics": { "r2": 0.66 },
  "params": { "learning_rate": 0.1, "max_depth": 5, "n_estimators": 200 },
  "dataset": {
    "path": "data/uber.csv",
    "n_samples": 199997,
    "n_features": 7,
    "train_size": 159997,
    "test_size": 40000,
    "test_size_ratio": 0.2,
    "random_state": 42
  }
}
```

## Пример использования из кода

```python
from src.config import DataConfig, ModelConfig
from src.data import load_data, clean_data, split_data
from src.features import add_time_features
from src.model import TaxiFareModel

config = DataConfig()
data = add_time_features(clean_data(load_data(config.data_path, config), config))
X_train, X_test, y_train, y_test = split_data(data, config)

model = TaxiFareModel(ModelConfig()).fit(X_train, y_train)
print("R²:", model.score(X_test, y_test))
```

## Тесты и линтер

```bash
pytest
ruff check .
```

## Воспроизводимость

`random_state=42` зафиксирован для разбиения данных, модели и подбора
гиперпараметров. Метрики сохраняются в `metrics.json` вместе с параметрами
и сведениями о данных, на которых они получены.
