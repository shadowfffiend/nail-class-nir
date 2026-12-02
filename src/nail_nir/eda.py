"""Воспроизводимые рисунки EDA и предпросмотр фактической аугментации."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from nail_nir.data import LABELS, read_csv
from nail_nir.preprocessing import build_transform


def create_figures(
    data_root: Path,
    manifest_path: Path,
    split_path: Path,
    config_path: Path,
    output_dir: Path,
) -> dict:
    if not data_root.is_dir():
        raise FileNotFoundError(f"Не найдены изображения: {data_root}")
    images = read_csv(manifest_path)
    selected = read_csv(split_path)
    config = OmegaConf.load(config_path)
    preprocessing = OmegaConf.to_container(config.preprocessing, resolve=True)
    train_rows = [row for row in selected if row["split"] == "train"]
    if not train_rows:
        raise ValueError(f"В {split_path} нет обучающих изображений")
    output_dir.mkdir(parents=True, exist_ok=True)

    image_counts = Counter(row["label"] for row in images)
    source_counts = Counter((row["label"], row["source_id"]) for row in images)
    unique_counts = Counter(label for label, _ in source_counts)
    y = np.arange(len(LABELS))
    fig, axis = plt.subplots(figsize=(11, 5), layout="constrained")
    axis.barh(
        y - 0.2, [image_counts[label] for label in LABELS], height=0.4, label="JPEG"
    )
    axis.barh(
        y + 0.2,
        [unique_counts[label] for label in LABELS],
        height=0.4,
        label="Исходные снимки",
    )
    axis.set_yticks(y, LABELS)
    axis.invert_yaxis()
    axis.set_xlabel("Количество")
    axis.legend()
    fig.savefig(output_dir / "class_distribution.png", dpi=160)
    plt.close(fig)

    examples = {}
    for label in LABELS:
        by_source = {}
        for row in train_rows:
            if row["label"] == label:
                by_source.setdefault(row["source_id"], row)
        examples[label] = list(by_source.values())[:3]
        if len(examples[label]) < 3:
            raise ValueError(
                f"Для класса {label} найдено менее трёх исходных снимков train"
            )

    fig, axes = plt.subplots(len(LABELS), 3, figsize=(9, 15), layout="constrained")
    for row_index, label in enumerate(LABELS):
        for column, row in enumerate(examples[label]):
            with Image.open(data_root / row["path"]) as image:
                axes[row_index, column].imshow(image.convert("RGB"))
            axes[row_index, column].set_title(
                label if column == 0 else row["source_id"][:24], fontsize=9
            )
            axes[row_index, column].axis("off")
    fig.savefig(output_dir / "train_examples.png", dpi=140)
    plt.close(fig)

    transform = build_transform(preprocessing, training=True)
    mean = np.asarray(preprocessing["mean"])
    std = np.asarray(preprocessing["std"])
    torch.manual_seed(42)
    fig, axes = plt.subplots(len(LABELS), 4, figsize=(12, 15), layout="constrained")
    for row_index, label in enumerate(LABELS):
        with Image.open(data_root / examples[label][0]["path"]) as image:
            original = image.convert("RGB")
            axes[row_index, 0].imshow(original)
            for column in range(1, 4):
                tensor = transform(original)
                preview = np.clip(tensor.permute(1, 2, 0).numpy() * std + mean, 0, 1)
                axes[row_index, column].imshow(preview)
        axes[row_index, 0].set_title(label, fontsize=9)
        for axis in axes[row_index]:
            axis.axis("off")
    fig.savefig(output_dir / "augmentation_preview.png", dpi=140)
    plt.close(fig)

    summary = {
        "images_by_class": {label: image_counts[label] for label in LABELS},
        "sources_by_class": {label: unique_counts[label] for label in LABELS},
        "preview_paths_by_class": {
            label: [row["path"] for row in examples[label]] for label in LABELS
        },
        "preprocessing": preprocessing,
        "figures": [
            "class_distribution.png",
            "train_examples.png",
            "augmentation_preview.png",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/images.csv"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/split.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/eda"))
    args = parser.parse_args()
    print(
        json.dumps(
            create_figures(
                args.data_root, args.manifest, args.split, args.config, args.output_dir
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
