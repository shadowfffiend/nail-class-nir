# Итоговая оценка на test

Модели и checkpoints были [зафиксированы до test](final_selection.md) по результатам validation. Все оценки выполнены на Windows-ПК из `C:\Users\stani\PycharmProjects\nail-class-nir` на одном split (`SHA-256 d395f9f5a857b5a406e841eb9126834e1d4ab1158552e5c0e7ff594d07326a79`). Размер test — 201 исходный снимок; дополнительных seed не запускали.

| Модель | Validation macro-F1 | Test macro-F1 | Test accuracy | Верно из 201 |
| --- | ---: | ---: | ---: | ---: |
| Dummy, most frequent | 0.0553 | 0.0542 | 0.1940 | 39 |
| HOG/LBP/HSV + SVM | 0.5041 | 0.4266 | 0.4527 | 91 |
| CNN scratch | 0.6848 | 0.6833 | 0.6716 | 135 |
| ResNet18, augmentation on, LR 1e-4 | 0.9565 | 0.9426 | 0.9403 | 189 |
| Swin-T, LR 1e-4 | 0.9467 | 0.9434 | 0.9403 | 189 |
| **EfficientNet-B0, LR 3e-4** | **0.9720** | **0.9527** | **0.9502** | **191** |

По заранее выбранному критерию macro-F1 лучший итоговый вариант — EfficientNet-B0 с LR 3e-4. На test у него 10 ошибок. Recall по классам: `Acral_Lentiginous_Melanoma` 0.9737 (37/38), `Healthy_Nail` 1.0000 (26/26), `Onychogryphosis` 0.9706 (33/34), `blue_finger` 0.9032 (28/31), `clubbing` 0.8974 (35/39), `pitting` 0.9697 (32/33). Наименьший recall — у `clubbing` и `blue_finger`.

Подробные `metrics.json` и `predictions.csv` нейросетей сохранены рядом с выбранными checkpoints в подпапках `evaluation_test/` на Windows-ПК. Для Dummy и SVM файлы `test_metrics.json` и `test_predictions.csv` находятся в `artifacts/baseline/<model>/`. Модуль `nail_nir.evaluate` сейчас сохраняет test-метрики в файлы и не добавляет отдельные test-runs в MLflow; существующие runs в MLflow содержат train/validation.

Ограничения: test невелик (201 снимок); разделение исключает пересечение вариантов одного исходного снимка между частями, но в датасете нет идентификаторов пациентов, поэтому независимость на уровне пациентов не подтверждена. Один seed не позволяет оценить разброс результатов между инициализациями. Это эксперимент по классификации изображений текущего состояния, а не клиническая оценка или прогноз развития заболевания.

После этой оценки проведены [дополнительные опыты регуляризации](regularization_study.md). Их повторный test приведён отдельно и не меняет порядок первоначального выбора моделей.
