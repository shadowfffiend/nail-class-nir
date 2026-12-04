# Эксперименты и артефакты для отчёта

## Статус

Обучение закончено. В первом этапе проведены 9 полноценных нейросетевых запусков: CNN scratch, по одному исходному запуску EfficientNet-B0 и Swin-T, два варианта ResNet18 с/без дополнительной аугментации и по два дополнительных значения learning rate для ResNet18 и EfficientNet-B0. Все четыре запуска очереди LR завершились с кодом 0. Отдельно обучены Dummy и HOG/LBP/HSV + SVM. После [фиксации выбранных вариантов](final_selection.md) выполнена [итоговая оценка на test](final_test.md). Затем проведены ещё четыре [исследовательских опыта регуляризации](regularization_study.md). Всего 13 полных нейросетевых запусков; новых обучений для текущего отчёта не требуется.

## Сколько обучений было

| Архитектура | До первого test | Дополнительно после test | Всего |
| --- | ---: | ---: | ---: |
| CNN scratch | 1 | 0 | 1 |
| ResNet18 | 4 | 0 | 4 |
| EfficientNet-B0 | 3 | 2 | 5 |
| Swin-T | 1 | 2 | 3 |
| **Итого нейросетевых запусков** | **9** | **4** | **13** |

Сначала Swin-T обучалась один раз. После первого test её обучили ещё дважды: с повышенным `weight_decay` и с `label_smoothing=0.05`. Dummy и SVM — отдельные классические ориентиры, в число 13 не входят. GPU smoke test также не считается исследовательским запуском.

## Все 13 конфигураций

WD — `weight_decay`, LS — `label_smoothing`. Указан **начальный** learning rate: во время обучения его мог уменьшить ReduceLROnPlateau. Все значения macro-F1 относятся к лучшей эпохе на validation.

| Этап | Модель | LR | Аугментация | WD | LS | Лучшая эпоха | Validation macro-F1 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Первый | CNN scratch | 1e-3 | Вкл. | 1e-4 | 0 | 28 | 0.6848 |
| Первый | ResNet18 | 1e-4 | Выкл. | 1e-4 | 0 | 14 | 0.9323 |
| Первый | ResNet18 | 1e-4 | Вкл. | 1e-4 | 0 | 15 | 0.9565 |
| Первый | ResNet18 | 3e-5 | Вкл. | 1e-4 | 0 | 5 | 0.9139 |
| Первый | ResNet18 | 3e-4 | Вкл. | 1e-4 | 0 | 10 | 0.9535 |
| Первый | EfficientNet-B0 | 1e-4 | Вкл. | 1e-4 | 0 | 9 | 0.9515 |
| Первый | EfficientNet-B0 | 3e-5 | Вкл. | 1e-4 | 0 | 7 | 0.9330 |
| Первый | EfficientNet-B0 | 3e-4 | Вкл. | 1e-4 | 0 | 15 | 0.9720 |
| После test | EfficientNet-B0 | 3e-4 | Вкл. | 1e-2 | 0 | 15 | 0.9619 |
| После test | EfficientNet-B0 | 3e-4 | Вкл. | 1e-4 | 0.05 | 6 | 0.9482 |
| Первый | Swin-T | 1e-4 | Вкл. | 1e-4 | 0 | 5 | 0.9467 |
| После test | Swin-T | 1e-4 | Вкл. | 1e-2 | 0 | 14 | 0.9561 |
| После test | Swin-T | 1e-4 | Вкл. | 1e-4 | 0.05 | 3 | 0.9415 |

В первом этапе сравнивали **архитектуру**, три значения LR для ResNet18 и EfficientNet-B0, а также аугментацию для ResNet18 при LR 1e-4. Во втором этапе для EfficientNet-B0 и Swin-T проверили по два изменения регуляризации; результаты повторного test приведены [отдельно](regularization_study.md). `batch_size` был фиксирован: 16 у CNN, ResNet18 и EfficientNet-B0, 8 у Swin-T из-за размера модели. CNN scratch использовала LR 1e-3; для Swin-T отдельного поиска LR не было. SVM (`C=1`, RBF, StandardScaler) не настраивали перебором.

Общие настройки: `seed=42`; максимум 30 эпох и early stopping после 5 эпох без улучшения validation macro-F1; AdamW; ReduceLROnPlateau (`factor=0.5`, `patience=2`); размер изображения 224×224; ImageNet mean/std. При включённой аугментации: вероятность горизонтального отражения 0.5, поворот до 10°, brightness и contrast по 0.1. Предобученные веса использовались для ResNet18, EfficientNet-B0 и Swin-T, CNN scratch обучалась с нуля. Дополнительные seed по решению пользователя не запускались.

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
