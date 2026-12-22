# Классификация состояний ногтей — НИР

Проект сравнивает классические признаки с SVM, собственную CNN, ResNet18, EfficientNet-B0 и Swin-T на одном проверенном разделении изображений.

## Ноутбук и быстрый запуск

[Открыть ноутбук НИР](notebooks/НИР_Дерин.ipynb). Сохранённые выводы включают общую таблицу экспериментов, кривые обучения и результаты контрольного прогона на CPU. Для просмотра на GitHub скачивать датасет не нужно.

1. Скачайте проект целиком через **Code → Download ZIP** или клонируйте репозиторий.
2. Скачайте [Nail Disease Detection на Kaggle](https://www.kaggle.com/datasets/nikhilgurav21/nail-disease-detection-dataset), версию 1. Распакуйте папки `train` и `validation` так, чтобы получились пути `data/raw/train/<класс>/<файл>.jpg` и `data/raw/validation/<класс>/<файл>.jpg`. В репозитории уже есть манифест и разбиение.
3. Установите `uv` и из корня проекта запустите:

   ```bash
   uv run --frozen --extra cpu jupyter lab notebooks/НИР_Дерин.ipynb
   ```

4. В JupyterLab выберите ядро **Python 3** и **Kernel → Restart Kernel and Run All Cells**. Ноутбук сверит датасет, построит EDA, обучит SVM и проверит обучение CNN на CPU. Результаты каждого прогона пишутся в отдельный каталог внутри `artifacts/notebook/`. Установка пакетов при первом запуске требует подключения к интернету.

Результаты полных экспериментов читаются из [сводных CSV](reports/results/README.md). Для повторного построения таблиц и кривых без JPEG установите `RUN_CPU_DEMO = False` в первой ячейке с кодом. В коротком прогоне CNN проходят два обучающих пакета и вся validation. Для просмотра его результатов не требуется запускать сервер MLflow.

## Оценка сохранённой модели

Архив `nail-class-nir-models.zip` в разделе [Releases](https://github.com/shadowfffiend/nail-class-nir/releases) содержит веса всех 16 нейросетевых запусков и трёх классических конфигураций из отчёта. Распакуйте его в корень проекта. Файлы окажутся в `artifacts/notebook_models/` вместе с манифестом и контрольными суммами.

Для оценки сохранённых весов достаточно подготовить датасет и запустить раздел 6 ноутбука. Например, для EfficientNet-B0 N04 установите `TEST_MODEL_FILE = "artifacts/notebook_models/N04/best.pt"`. Для SVM после подбора используйте `artifacts/notebook_models/svm_tuned/model.joblib`. Чтобы пропустить демонстрационное обучение в начале ноутбука, установите `RUN_CPU_DEMO = False`.

## Структура

- `data/raw/` — скачанный датасет Kaggle, только локально;
- `data/splits/` — манифесты аудита и готового разбиения;
- `src/nail_nir/` — повторяемый код обработки, обучения и оценки;
- `configs/` — параметры экспериментов Hydra;
- `notebooks/` — ноутбук для просмотра результатов и воспроизведения основного сценария;
- `artifacts/` — локальные веса из Releases и результаты новых запусков;
- `reports/` — материалы исследования и сводные метрики.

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

Расширенный [анализ качества данных и ошибок](reports/data_error_analysis.md) включает случайные примеры, показатели оформления JPEG, галереи ошибок и парные bootstrap-интервалы. Он воспроизводится командой `uv run --frozen --extra cpu python -m nail_nir.analysis` при наличии локальной выгрузки экспериментов с Windows. [Проверки устойчивости и подбор SVM](reports/validation_followup.md) содержат отдельные команды и результаты на validation. Навигация по всем материалам — в [reports/README.md](reports/README.md).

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

Аналогично выбираются `model=cnn_scratch`, `model=efficientnet_b0` и `model=swin_t`. Параметры меняются через Hydra, например `model.learning_rate=0.0003 model.batch_size=8`. Каждый набор параметров даёт отдельный запуск MLflow. В исследовании настройки сравнивались на одном `seed=42`. Если Swin-T не помещается в видеопамять, уменьшите batch через `model.batch_size=4` и зафиксируйте это изменение при сравнении метрик.

Hydra сохраняет checkpoint, историю и сводку в `artifacts/neural/`. MLflow использует локальную базу `artifacts/mlflow.db` и каталог артефактов `mlruns/`; оба исключены из Git. Повторная оценка сохранённой модели запускается модулем `nail_nir.evaluate` с аргументом `--checkpoint`. По умолчанию он работает с validation. Итоговый `test` выполнен после [фиксации конфигураций](reports/final_selection.md); результаты и ограничения приведены в [отчёте](reports/final_test.md). Дополнительные опыты регуляризации после первого test описаны [отдельно](reports/regularization_study.md). Параметр `train.label_smoothing` применяется только к функции потерь при обучении; validation loss считается без сглаживания для сопоставимости запусков.

План уточняющих опытов от 9 декабря включает повышение лимита эпох CNN scratch, больший размер входа EfficientNet-B0 и выборку по исходным снимкам. Настройки, гипотезы и команды Windows приведены в [плане опытов](reports/followup_training_plan.md).

Все три опыта завершены. [Итоговое сравнение](reports/followup_training_results.md) содержит проверенные метрики, кривые и сверку первых 30 эпох CNN; [актуальная локальная копия MLflow](reports/README.md#актуальная-копия-mlflow-на-ubuntu) включает 16 полных нейросетевых обучений.

## Очередь подбора learning rate на Windows

`scripts/queue_lr_search.py` последовательно запускает ResNet18 и EfficientNet-B0 с `learning_rate=3e-5` и `3e-4`, при `seed=42` и включённой аугментации. Значение `1e-4` уже проверяется исходными конфигурациями моделей. Перед обучением очередь проверяет данные и CUDA; при ошибке останавливается и записывает причину в `artifacts/lr_search/`. Текущий ход виден в `queue-status.json`, отдельные логи — в `<model>_lr_<rate>.log`. Для проверки плана без обучения:

```bash
python scripts/queue_lr_search.py --source-revision <полный-hash-коммита> --dry-run
```

На ПК очередь запускается через Планировщик заданий Windows, чтобы обучение и логи не зависели от активного SSH-сеанса.
