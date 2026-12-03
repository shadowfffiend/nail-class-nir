# Эксперименты и артефакты для отчёта

## Статус

Обучение закончено. В первом этапе проведены 9 полноценных нейросетевых запусков: CNN scratch, по одному исходному запуску EfficientNet-B0 и Swin-T, два варианта ResNet18 с/без дополнительной аугментации и по два дополнительных значения learning rate для ResNet18 и EfficientNet-B0. Все четыре запуска очереди LR завершились с кодом 0. Отдельно обучены Dummy и HOG/LBP/HSV + SVM. После [фиксации выбранных вариантов](final_selection.md) выполнена [итоговая оценка на test](final_test.md). Затем проведены ещё четыре [исследовательских опыта регуляризации](regularization_study.md). Всего 13 полных нейросетевых запусков; новых обучений для текущего отчёта не требуется.

## Что подбирали

| Модель | Learning rate | Доп. аугментация train | Batch size | Лучшая эпоха | Validation macro-F1 |
| --- | ---: | --- | ---: | ---: | ---: |
| CNN scratch | 1e-3 | Включена | 16 | 28 | 0.6848 |
| ResNet18 | 1e-4 | Выключена | 16 | 14 | 0.9323 |
| **ResNet18** | **1e-4** | **Включена** | **16** | **15** | **0.9565** |
| ResNet18 | 3e-5 | Включена | 16 | 5 | 0.9139 |
| ResNet18 | 3e-4 | Включена | 16 | 10 | 0.9535 |
| EfficientNet-B0 | 1e-4 | Включена | 16 | 9 | 0.9515 |
| EfficientNet-B0 | 3e-5 | Включена | 16 | 7 | 0.9330 |
| **EfficientNet-B0** | **3e-4** | **Включена** | **16** | **15** | **0.9720** |
| Swin-T | 1e-4 | Включена | 8 | 5 | 0.9467 |

Таким образом, экспериментально сравнивали **архитектуру**, `learning_rate` (3e-5, 1e-4, 3e-4 для ResNet18 и EfficientNet-B0) и включение дополнительной аугментации (только для ResNet18 при LR 1e-4). `batch_size` 8 у Swin-T был задан из-за размера модели, а не подбирался по метрике. CNN scratch использовала LR 1e-3; для Swin-T отдельного поиска LR не было. SVM (`C=1`, RBF, StandardScaler) также не настраивали перебором.

После первого test у EfficientNet-B0 и Swin-T отдельно сравнили `weight_decay=1e-4` с `1e-2` и `label_smoothing=0` с `0.05`, по одному изменению на запуск. Эти четыре опыта и их результаты описаны в [дополнительном исследовании](regularization_study.md).

Остальное было фиксировано: `seed=42`; максимум 30 эпох и early stopping после 5 эпох без улучшения validation macro-F1; AdamW с `weight_decay=1e-4`; ReduceLROnPlateau (`factor=0.5`, `patience=2`); размер изображения 224×224; ImageNet mean/std. При включённой аугментации: вероятность горизонтального отражения 0.5, поворот до 10°, brightness и contrast по 0.1. Предобученные веса использовались для ResNet18, EfficientNet-B0 и Swin-T, CNN scratch обучалась с нуля. Дополнительные seed по решению пользователя не запускались.

## Копия с Windows от 3 декабря 2026 года

В `artifacts/windows_export_2026-12-03/` лежат:

- `source.tar.gz` — исходный архив первого этапа с Windows, SHA-256 `294923f418cced6e7732f7fe4eaa4c80172898d0c14af800fe83e02695a175e2`;
- `source_regularization.tar.gz` — дополнительный архив четырёх опытов регуляризации и обновлённого MLflow, SHA-256 `4dd2062cfa69630fda5ae58ad5f59808107d5ef0b0528c123f436f47d5e0b6ba`;
- `artifacts/` — checkpoints, Hydra-конфигурации, логи, EDA, baseline, validation/test-метрики и предсказания;
- `mlruns/` и `artifacts/mlflow.db` — оригинальные артефакты и база MLflow;
- `mlflow_ubuntu.db` — переносимая копия базы до опытов регуляризации;
- `mlflow_ubuntu_regularization.db` — переносимая копия обновлённой базы, в которой только пути к артефактам изменены на локальные Ubuntu-пути; оригинальная база не менялась;
- `data/splits/` — точные файлы разбиения, использованные на Windows.

Проверено: SHA-256 обоих скачанных архивов совпадает с Windows; `PRAGMA quick_check` обновлённой базы MLflow возвращает `ok`; локальный MLflowClient открывает эксперимент `nail-nir` с 13 runs и читает их артефакты. Ещё один run в базе — отдельный GPU smoke test. В копии присутствуют 13 checkpoints, шесть файлов test-метрик первого этапа и четыре файла повторной test-оценки.

Для просмотра копии MLflow на Ubuntu из корня проекта:

```bash
.venv/bin/mlflow server \
  --backend-store-uri "sqlite:////home/stanislav/MIREA/NIR/nail-class-nir/artifacts/windows_export_2026-12-03/mlflow_ubuntu_regularization.db" \
  --host 127.0.0.1 --port 5051
```

Затем открыть `http://127.0.0.1:5051/`, выбрать **Model training → Runs → nail-nir**. В MLflow записаны обучение и validation. Оба этапа test сохранены в `artifacts/` и сведены в [первом отчёте](final_test.md) и [дополнительном исследовании](regularization_study.md); отдельные test-runs в MLflow не создавались.

У локального `data/splits/split.csv` и Windows-версии одинаковые 3085 строк, но разные переводы строк и SHA-256. Checkpoints проверяют SHA-256 файла, поэтому для повторной оценки нужно указывать `--split artifacts/windows_export_2026-12-03/data/splits/split.csv` и соответствующий `--data-root`; для написания отчёта эта разница не влияет на уже сохранённые результаты.
