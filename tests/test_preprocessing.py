"""Проверки общего контракта преобразований train и validation."""

import numpy as np
import pytest
from PIL import Image

from nail_nir.preprocessing import build_transform, legacy_preprocessing


def test_validation_is_deterministic_and_train_can_disable_augmentation():
    image = Image.fromarray(np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3))
    spec = legacy_preprocessing(24)
    validation = build_transform(spec, training=False)
    assert (validation(image) == validation(image)).all()

    spec["augmentation"]["enabled"] = False
    train_without_augmentation = build_transform(spec, training=True)
    assert (train_without_augmentation(image) == validation(image)).all()


def test_invalid_augmentation_probability_is_rejected():
    spec = legacy_preprocessing(24)
    spec["augmentation"]["horizontal_flip_probability"] = 1.5
    with pytest.raises(ValueError, match="параметры аугментации"):
        build_transform(spec, training=True)
