"""Модели для сравнения классических CNN и Transformer."""

from __future__ import annotations

from urllib.error import URLError

from torch import nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet18_Weights,
    Swin_T_Weights,
    efficientnet_b0,
    resnet18,
    swin_t,
)


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        blocks = []
        in_channels = 3
        for out_channels in (32, 64, 128, 256):
            blocks.extend(
                (
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                )
            )
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if name == "cnn_scratch":
        return SmallCNN(num_classes)

    builders = {
        "resnet18": (resnet18, ResNet18_Weights.IMAGENET1K_V1),
        "efficientnet_b0": (efficientnet_b0, EfficientNet_B0_Weights.IMAGENET1K_V1),
        "swin_t": (swin_t, Swin_T_Weights.IMAGENET1K_V1),
    }
    if name not in builders:
        raise ValueError(
            f"Неизвестная модель '{name}'. Доступны: cnn_scratch, {', '.join(builders)}"
        )
    builder, default_weights = builders[name]
    try:
        model = builder(weights=default_weights if pretrained else None)
    except (OSError, URLError) as error:
        raise RuntimeError(
            f"Не удалось загрузить предобученные веса {name}. "
            "Проверьте доступ в интернет на машине обучения или кэш TorchVision."
        ) from error

    if name == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "efficientnet_b0":
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        model.head = nn.Linear(model.head.in_features, num_classes)
    return model
