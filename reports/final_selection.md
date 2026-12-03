# Фиксация моделей перед итоговой оценкой

Выбор сделан по `validation` (201 исходный снимок, seed 42). `test` при выборе не использовался. Критерий выбора внутри каждой архитектуры — максимальный `validation` macro-F1 из сохранённого `best.pt`. Дополнительные seed по решению пользователя не запускаются.

| Архитектура | Выбранный вариант | Best epoch | Validation macro-F1 | Checkpoint |
| --- | --- | ---: | ---: | --- |
| CNN scratch | `architecture_baseline` | 28 | 0.6848 | `artifacts/neural/architecture_baseline/cnn_scratch/seed_42/20261202_182740/best.pt` |
| ResNet18 | `resnet18_aug_on`, LR 1e-4 | 15 | 0.9565 | `artifacts/neural/resnet18_aug_on/resnet18/seed_42/20261202_182353/best.pt` |
| EfficientNet-B0 | `efficientnet_b0_lr_3e_4`, LR 3e-4 | 15 | 0.9720 | `artifacts/neural/efficientnet_b0_lr_3e_4/efficientnet_b0/seed_42/20261202_190147/best.pt` |
| Swin-T | `architecture_baseline`, LR 1e-4 | 5 | 0.9467 | `artifacts/neural/architecture_baseline/swin_t/seed_42/20261202_183837/best.pt` |

Остальные проверенные варианты: ResNet18 без аугментации 0.9323, LR 3e-5 0.9139, LR 3e-4 0.9535; EfficientNet-B0 LR 1e-4 0.9515, LR 3e-5 0.9330. В таблице приведены метрики лучших эпох, а не последних эпох обучения.

Для классического ориентира перед итоговой оценкой обучаются `DummyClassifier` и HOG/LBP/HSV + SVM на том же Windows-ПК и том же split. Их гиперпараметры фиксированы в `baseline.py`.

`test` оценивается один раз для этих фиксированных вариантов. По результатам `test` новые гиперпараметры не выбираются. Основная метрика — macro-F1; дополнительно приводятся accuracy, recall по классам и матрица ошибок. Split SHA-256 нейросетевых checkpoints: `d395f9f5a857b5a406e841eb9126834e1d4ab1158552e5c0e7ff594d07326a79`.
