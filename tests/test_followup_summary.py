"""Проверки повторного подсчёта метрик и сравнения журналов CNN."""

from copy import deepcopy
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nail_nir.baseline import measure
from nail_nir.data import LABELS


@pytest.fixture
def summary_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return import_module("summarize_followup")


def test_matching_macro_f1_does_not_hide_wrong_confusion_matrix(summary_module):
    actual = measure(list(LABELS), np.asarray(LABELS))
    saved = deepcopy(actual)
    saved["confusion_matrix"][0][0] = 0
    saved["confusion_matrix"][0][1] = 1

    with pytest.raises(ValueError, match="confusion_matrix"):
        summary_module.validate_metrics(saved, actual, Path("validation_predictions.csv"))


def test_cnn_prefix_compares_used_learning_rate(summary_module):
    history = pd.DataFrame(
        {key: [0.2, 0.3, 0.4] for key in summary_module.HISTORY_COLUMNS}
    )
    old = history.assign(learning_rate=[0.001, 0.0005, 0.0005])
    new = history.assign(learning_rate=[0.001, 0.001, 0.0005])
    control = SimpleNamespace(history=old, config={"model": {"learning_rate": 0.001}})
    result = summary_module.cnn_prefix(control, SimpleNamespace(history=new))

    assert result["metrics"]["learning_rate"] == {
        "matching_epochs": 3,
        "first_different_epoch": None,
        "max_absolute_difference": 0.0,
    }
