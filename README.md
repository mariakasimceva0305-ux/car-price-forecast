# Прогноз цен объявлений на автомобили

Учебный проект по прогнозированию медианной цены объявления через два календарных месяца. Источник данных — месячные агрегаты объявлений Drom. Февральский расчёт охватывает 239 моделей автомобилей.

## Результаты

Единый контроль — март–май 2025 года, 620 пар «модель автомобиля × месяц». Основная метрика — средняя абсолютная ошибка в рублях. Дополнительно посчитаны медианная абсолютная процентная ошибка и R² цены и её изменения.

| Метод | Окно обучения | MAE, ₽ | Медианная ошибка, % |
|---|---|---:|---:|
| Перенос последней цены | — | 350 785 | 10,11 |
| Сегментный тренд | Расширяющееся | **347 089** | 10,32 |
| Сегментный тренд с поправкой CatBoost | 24 месяца | 348 688 | **10,08** |

На контроле сегментный тренд снизил MAE на 1,05% относительно переноса цены. Для февраля 2027 рассчитаны все три сценария.

## Запуск

Понадобится Python 3.12. Из корня репозитория можно проверить опубликованные результаты и открыть таблицу прогнозов.

```bash
python -m pip install -r requirements.txt
python -m car_price.check --results results
python -m http.server 8000
```

Веб-таблица доступна по адресу `http://localhost:8000/dashboard/` после запуска сервера.

Для пересчёта положите исходные `ml_dataset.csv` и `drom_all_267.csv` в папку `data/` или укажите их каталог через `--data-dir`. CSV передаются отдельно. Схема входов и команда агрегации описаны в [документации по данным](docs/Data.md).

```bash
python -m car_price.collect audit --data-dir data --output runs/input
python -m car_price.benchmark --data-dir data --output runs/benchmark
python -m car_price.window_study --data-dir data --output runs/windows
python -m car_price.scenario --data-dir data --output runs/scenario
```

## Материалы

- [Архитектура расчёта](docs/Architecture.md)
- [Метрики экспериментов](results/benchmark/metrics.csv) и [сравнение окон обучения](results/windows/metrics.csv)
- [Февральские сценарии, CSV](results/scenario/february_2027.csv)
- [Итоговый отчёт, PDF](docs/report/Report.pdf)
- [Презентация, PPTX](docs/presentation/Presentation.pptx)
