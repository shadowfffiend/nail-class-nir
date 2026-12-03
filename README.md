# Классификация состояний ногтей — НИР

Проект сравнивает классические признаки с SVM, собственную CNN, ResNet18, EfficientNet-B0 и Swin-T на одном проверенном разделении изображений.

## Структура

- `data/raw/` — скачанный датасет Kaggle, только локально;
- `data/splits/` — воспроизводимый манифест разделения (будет создан после аудита);
- `src/nail_nir/` — повторяемый код обработки, обучения и оценки;
- `configs/` — параметры экспериментов Hydra;
- `notebooks/` — исследование данных и ошибок;
- `artifacts/` — веса и другие большие результаты, только локально;
- `reports/` — материалы отчёта и презентации.

## Окружение Ubuntu (CPU)

Из этой папки выполните:

```bash
uv sync --extra cpu
uv run --extra cpu python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
uv run --extra cpu jupyter lab notebooks
```

## Окружение Windows (GPU)

После переноса кода через Git и датасета отдельно выполните в PowerShell из папки проекта:

```powershell
uv sync --extra gpu --no-dev
uv run --extra gpu --no-dev python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA недоступна')"
```

Для обучения на Windows `torch.cuda.is_available()` должен вернуть `True`. Версии зависимостей берутся из общего `uv.lock`.

## Данные

Источник: [Nail Disease Detection на Kaggle](https://www.kaggle.com/datasets/nikhilgurav21/nail-disease-detection-dataset), версия 1, лицензия CC BY-NC-SA 4.0. В текущем архиве 3835 JPEG-файлов: 3744 в `train/` и 91 в `validation/`. Исходное разделение не используйте для итоговой оценки до проверки дубликатов: некоторые базовые имена изображений встречаются в обеих частях.

Проверка показала 1337 базовых имён снимков и 21 имя, встречающееся в обеих исходных частях. Все изображения читаются и имеют размер 416×416. Для воспроизведения аудита и разбиения выполните из корня проекта:

```bash
uv run --extra cpu python -m nail_nir.data audit
uv run --extra cpu python -m nail_nir.data split
```

Разделение фиксируется seed `42`, выполняется по исходным снимкам примерно в пропорции 70/15/15. В `data/splits/` записаны манифесты и сводки; пути в CSV указаны относительно `data/raw/` и работают на Ubuntu и Windows. В validation и test используется по одному варианту каждого исходного снимка.

## EDA и предобработка

После проверки данных постройте таблицу и визуальные примеры из корня проекта:

```bash
uv run --extra cpu python -m nail_nir.eda
```

Рисунки `class_distribution.png`, `train_examples.png` и `augmentation_preview.png` вместе со сводкой создаются в `artifacts/eda/`. Примеры выбираются только из train. Датасет уже содержит изменённые варианты исходных снимков; визуальные примеры помогают проверить их качество перед обучением.

Обучение и оценка используют единую секцию `preprocessing` в `configs/train.yaml`: размер, RGB-нормализацию и параметры случайных отражений, поворотов и изменения яркости/контраста. Случайные преобразования применяются только к train. Конфигурация сохраняется в checkpoint и MLflow; при повторной оценке checkpoint используются его сохранённые параметры предобработки. Например, `preprocessing.augmentation.enabled=false` отключает дополнительную аугментацию для контрольного опыта.

## Первый воспроизводимый эксперимент

```bash
uv run --extra cpu python -m nail_nir.baseline train
```

Команда обучает `DummyClassifier` и SVM на признаках HOG/LBP/HSV, сохраняет модели, предсказания и метрики validation в `artifacts/baseline/`. Для итоговой оценки после фиксации моделей выполнена команда `python -m nail_nir.baseline final-test` в том же окружении; результаты приведены в [отчёте](reports/final_test.md).

## Нейросетевые модели

Короткая проверка полного цикла на CPU (один batch, метрика **не** является результатом исследования):

```bash
uv run --extra cpu python -m nail_nir.train model=cnn_scratch train.epochs=1 train.max_train_batches=1 train.max_validation_batches=1 experiment=nail-nir-smoke
```

Полный запуск на Windows выполняется из корня проекта после проверки CUDA, например:

```powershell
uv run --extra gpu --no-dev python -m nail_nir.train model=resnet18 train.seed=42
```

Аналогично выбираются `model=cnn_scratch`, `model=efficientnet_b0` и `model=swin_t`. Параметры меняются через Hydra, например `model.learning_rate=0.0003 model.batch_size=8`; каждый набор параметров даёт отдельный запуск MLflow. В текущем исследовании модели и небольшое число настроек сравнивались на одном `seed=42`; дополнительные seed по решению пользователя не запускались. Если Swin-T не помещается в видеопамять, уменьшите batch через `model.batch_size=4` и зафиксируйте изменение в отчёте.

Hydra сохраняет checkpoint, историю и сводку в `artifacts/neural/`. MLflow использует локальную базу `artifacts/mlflow.db` и каталог артефактов `mlruns/`; оба исключены из Git. Повторная оценка сохранённой модели запускается модулем `nail_nir.evaluate` с аргументом `--checkpoint`. По умолчанию он работает с validation. Итоговый `test` выполнен после [фиксации конфигураций](reports/final_selection.md); результаты и ограничения приведены в [отчёте](reports/final_test.md). Дополнительные опыты регуляризации после первого test описаны [отдельно](reports/regularization_study.md). Параметр `train.label_smoothing` применяется только к функции потерь при обучении; validation loss считается без сглаживания для сопоставимости запусков.

## Очередь подбора learning rate на Windows

`scripts/queue_lr_search.py` последовательно запускает ResNet18 и EfficientNet-B0 с `learning_rate=3e-5` и `3e-4`, при `seed=42` и включённой аугментации. Значение `1e-4` уже проверяется исходными конфигурациями моделей. Перед обучением очередь проверяет данные и CUDA; при ошибке останавливается и записывает причину в `artifacts/lr_search/`. Текущий ход виден в `queue-status.json`, отдельные логи — в `<model>_lr_<rate>.log`. Для проверки плана без обучения:

```bash
python scripts/queue_lr_search.py --source-revision <полный-hash-коммита> --dry-run
```

На ПК очередь запускается через Планировщик заданий Windows, чтобы обучение и логи не зависели от активного SSH-сеанса.
