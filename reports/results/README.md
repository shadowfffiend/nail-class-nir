# Сохранённые результаты НИР

Эти файлы используются в [ноутбуке](../../notebooks/НИР_Дерин.ipynb) и соответствуют сводке, подготовленной для отчёта 9 декабря 2026 года.

- [experiment_summary.csv](experiment_summary.csv) содержит 16 обучений нейросетей, DummyClassifier, исходный SVM и SVM после подбора. Идентификаторы `N01`–`N16` совпадают с таблицей отчёта. `selected_by_validation` отмечает лучший по validation запуск внутри каждой нейросетевой архитектуры. `test_correct` сверено по сохранённым ответам из `predictions.csv`.
- [training_history.csv](training_history.csv) содержит историю каждой эпохи из сохранённых `history.json`. Указаны train loss, validation loss, validation macro-F1, validation accuracy и learning rate.
- [paired_intervals.csv](paired_intervals.csv) содержит разности macro-F1 для трёх предобученных моделей и границы парных 95%-интервалов. Оценка выполнена по 201 тестовому снимку с 10 000 бутстрэп-повторами.

Сводка взята из локальных `artifacts/report_revision_2026-12-09/{neural_results,classical_results,paired_intervals}.json`. Истории относятся к тем же запускам и взяты из каталогов исходных обучений. В notebook-демонстрации используются те же групповые выборки. Новые демонстрационные метрики сохраняются отдельно в `artifacts/notebook/`.
