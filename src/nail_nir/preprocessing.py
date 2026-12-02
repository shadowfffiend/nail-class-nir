"""Единые преобразования изображений для обучения, оценки и визуального аудита."""

from __future__ import annotations

from collections.abc import Mapping

from torchvision import transforms


def build_transform(spec: Mapping, *, training: bool) -> transforms.Compose:
    image_size = int(spec["image_size"])
    mean = tuple(float(value) for value in spec["mean"])
    std = tuple(float(value) for value in spec["std"])
    augmentation = spec["augmentation"]
    flip_probability = float(augmentation["horizontal_flip_probability"])
    rotation_degrees = float(augmentation["rotation_degrees"])
    brightness = float(augmentation["brightness"])
    contrast = float(augmentation["contrast"])
    if image_size < 1 or len(mean) != 3 or len(std) != 3 or any(x <= 0 for x in std):
        raise ValueError("Некорректны image_size, mean или std в preprocessing")
    if (
        not 0 <= flip_probability <= 1
        or min(rotation_degrees, brightness, contrast) < 0
    ):
        raise ValueError("Некорректны параметры аугментации в preprocessing")

    operations: list = [transforms.Resize((image_size, image_size))]
    if training and bool(augmentation["enabled"]):
        operations.extend(
            (
                transforms.RandomHorizontalFlip(p=flip_probability),
                transforms.RandomRotation(rotation_degrees),
                transforms.ColorJitter(brightness=brightness, contrast=contrast),
            )
        )
    operations.extend((transforms.ToTensor(), transforms.Normalize(mean, std)))
    return transforms.Compose(operations)


def legacy_preprocessing(image_size: int) -> dict:
    """Преобразования старых checkpoint до появления конфигурации preprocessing."""
    return {
        "image_size": image_size,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "augmentation": {
            "enabled": True,
            "horizontal_flip_probability": 0.5,
            "rotation_degrees": 10,
            "brightness": 0.1,
            "contrast": 0.1,
        },
    }
