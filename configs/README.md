`train.yaml` содержит общие параметры нейросетевого обучения и единую секцию `preprocessing`. В `model/` находятся конфигурации собственной CNN, ResNet18, EfficientNet-B0 и Swin-T. Модель, настройки обработки и seed выбираются при запуске через Hydra, например `model=swin_t train.seed=123 preprocessing.augmentation.enabled=false`.

`trial` различает варианты эксперимента в именах запусков MLflow и каталогах checkpoint. `source_revision` передаётся при запуске с ноутбука как hash Git-коммита и сохраняется вместе с метриками и checkpoint.

Для предобученных моделей используются зафиксированные веса ImageNet-1K V1 из TorchVision. Максимум — 30 эпох, остановка после пяти эпох без роста macro F1 на validation. Исходный test во время обучения не читается. Полный состав параметров сохраняется в MLflow и в папке запуска Hydra.
