# Дополнительное исследование регуляризации

Этот этап согласован после [первой итоговой оценки на test](final_test.md). Его цель — проверить, помогают ли два способа регуляризации EfficientNet-B0 и Swin-T. Повторно используемый `test` рассматривается как исследовательский benchmark: его результаты нельзя выдавать за новую независимую оценку после подбора.

План зафиксирован в коммите `e3d834dffe7d07a1cd1881837daad568a3700c59` и скрипте `scripts/queue_regularization_study.py` до запуска. Для каждой архитектуры меняется только один параметр относительно её лучшей исходной конфигурации:

| Модель | Исходный LR | Опыт | Изменение | Остальное |
| --- | ---: | --- | --- | --- |
| EfficientNet-B0 | 3e-4 | `posttest_efficientnet_b0_wd_1e_2` | `weight_decay: 1e-4 → 1e-2` | `label_smoothing=0` |
| EfficientNet-B0 | 3e-4 | `posttest_efficientnet_b0_ls_005` | `label_smoothing: 0 → 0.05` | `weight_decay=1e-4` |
| Swin-T | 1e-4 | `posttest_swin_t_wd_1e_2` | `weight_decay: 1e-4 → 1e-2` | `label_smoothing=0` |
| Swin-T | 1e-4 | `posttest_swin_t_ls_005` | `label_smoothing: 0 → 0.05` | `weight_decay=1e-4` |

Во всех опытах сохранены `seed=42`, train-аугментация, разделение данных, batch size модели, максимум 30 эпох и early stopping по validation macro-F1. При label smoothing сглаживание применяется только к обучающей функции потерь; validation loss считается обычным CrossEntropy, чтобы оставаться сопоставимым с первым этапом. Сначала выполняются все четыре обучения, затем отдельная оценка их лучших checkpoints на `test`.

## Результаты

Очередь завершилась 3 декабря 2026 года: preflight, четыре обучения и четыре повторные оценки на `test` прошли успешно. Все checkpoints относятся к прежнему split (SHA-256 `d395f9f5a857b5a406e841eb9126834e1d4ab1158552e5c0e7ff594d07326a79`); в validation и test по 201 снимку.

| Модель | Настройка | Лучшая эпоха | Validation macro-F1 | Повторный test macro-F1 | Test accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| EfficientNet-B0 | Исходная: WD 1e-4, LS 0 | 15 | **0.9720** | 0.9527 | 0.9502 |
| EfficientNet-B0 | WD 1e-2, LS 0 | 15 | 0.9619 | **0.9673** | **0.9652** |
| EfficientNet-B0 | WD 1e-4, LS 0.05 | 6 | 0.9482 | 0.9243 | 0.9204 |
| Swin-T | Исходная: WD 1e-4, LS 0 | 5 | 0.9467 | 0.9434 | 0.9403 |
| Swin-T | WD 1e-2, LS 0 | 14 | **0.9561** | **0.9663** | **0.9652** |
| Swin-T | WD 1e-4, LS 0.05 | 3 | 0.9415 | 0.9284 | 0.9254 |

WD — `weight_decay`, LS — `label_smoothing`. Увеличение WD улучшило validation для Swin-T, но снизило её для EfficientNet-B0. На повторном `test` оба WD-варианта верно классифицировали 194 из 201 снимка: EfficientNet-B0 исправила четыре прежние ошибки и допустила одну новую, Swin-T исправила шесть и допустила одну новую. У EfficientNet-B0 при этом recall класса `Acral_Lentiginous_Melanoma` снизился с 37/38 до 36/38, тогда как recall `blue_finger` вырос с 28/31 до 30/31. Сглаживание меток 0.05 ухудшило macro-F1 обеих моделей и на validation, и на повторном test.

Разница в несколько снимков при единственном seed и повторном использовании test не доказывает превосходство новой конфигурации. Первый, заранее зафиксированный [итоговый test](final_test.md) сохраняется как основной результат; эта таблица показывает чувствительность моделей к регуляризации. Для независимого подтверждения нового победителя потребовались бы новые данные или иной протокол оценки.

Подробные `summary.json`, `history.json`, `best.pt`, `evaluation_test/metrics.json` и предсказания лежат в `artifacts/windows_export_2026-12-03/artifacts/regularization_study/<trial>/` на Ubuntu и в `C:\Users\stani\PycharmProjects\nail-class-nir\artifacts\regularization_study\<trial>\` на Windows. Логи и общий статус — там же в `queue-status.json`.
