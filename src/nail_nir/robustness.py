"""Парная оценка сохранённой модели при изменениях входных изображений validation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageFilter
from PIL import __version__ as pillow_version
from torch.utils.data import DataLoader, Dataset

from nail_nir.baseline import measure
from nail_nir.data import LABELS, load_split
from nail_nir.models import build_model
from nail_nir.preprocessing import build_transform, legacy_preprocessing

CONDITIONS = {
    "original": "RGB без дополнительного преобразования",
    "border_mask_5pct": "Край 5% с каждой стороны заменяется средним RGB нормализации; размер сохраняется",
    "median_3": "Медианный фильтр Pillow 3×3 поканально в RGB",
    "center_crop_90pct": "Центральная область 90% ширины и высоты, затем штатный resize",
    "perimeter_only_15pct": "Внешние 15% с каждой стороны сохранены; центр заменяется средним RGB нормализации",
}


def perturb(image: Image.Image, name: str, fill: tuple[int, int, int]) -> Image.Image:
    if name == "original":
        return image
    if name == "median_3":
        return image.filter(ImageFilter.MedianFilter(size=3))
    width, height = image.size
    if name == "center_crop_90pct":
        crop_width, crop_height = (
            max(1, round(width * 0.9)),
            max(1, round(height * 0.9)),
        )
        left = (width - crop_width) // 2
        top = (height - crop_height) // 2
        return image.crop((left, top, left + crop_width, top + crop_height))
    if name == "border_mask_5pct":
        left, top = int(width * 0.05), int(height * 0.05)
        center = image.crop((left, top, width - left, height - top))
        masked = Image.new("RGB", image.size, fill)
        masked.paste(center, (left, top))
        return masked
    if name == "perimeter_only_15pct":
        left, top = int(width * 0.15), int(height * 0.15)
        masked = image.copy()
        masked.paste(fill, (left, top, width - left, height - top))
        return masked
    raise ValueError(f"Неизвестное преобразование: {name}")


def read_image(path: Path) -> Image.Image:
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except OSError as error:
        raise ValueError(f"Не удалось загрузить изображение {path}: {error}") from error


class ValidationImages(Dataset):
    def __init__(self, rows, data_root, preprocessing, condition, fill) -> None:
        self.rows = rows
        self.data_root = data_root
        self.transform = build_transform(preprocessing, training=False)
        self.condition = condition
        self.fill = fill

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = read_image(self.data_root / self.rows[index]["path"])
        return self.transform(perturb(image, self.condition, self.fill))


def predict(model, images, batch_size: int) -> np.ndarray:
    loader = DataLoader(images, batch_size=batch_size, shuffle=False, num_workers=0)
    with torch.inference_mode():
        return torch.cat([model(batch).softmax(dim=1) for batch in loader]).numpy()


def write_examples(rows, data_root, output_dir, fill, image_size: int) -> None:
    from matplotlib import pyplot as plt

    first_by_label = {}
    for row in rows:
        first_by_label.setdefault(row["label"], row)
    examples = [first_by_label[label] for label in LABELS if label in first_by_label]
    figure, axes = plt.subplots(
        len(examples), len(CONDITIONS), figsize=(13, 13), squeeze=False
    )
    for row_index, row in enumerate(examples):
        image = read_image(data_root / row["path"])
        for column, condition in enumerate(CONDITIONS):
            transformed = perturb(image, condition, fill).resize(
                (image_size, image_size), Image.Resampling.BILINEAR
            )
            axis = axes[row_index, column]
            axis.imshow(transformed)
            axis.set_xticks([])
            axis.set_yticks([])
            if row_index == 0:
                axis.set_title(condition)
            if column == 0:
                axis.set_ylabel(row["label"].replace("_", " "))
    figure.tight_layout()
    figure.savefig(output_dir / "transform_examples.png", dpi=140)
    plt.close(figure)
    (output_dir / "transform_examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def compare_predictions(
    path: Path, rows: list[dict[str, str]], predicted: np.ndarray
) -> dict:
    with path.open(encoding="utf-8", newline="") as handle:
        reference_rows = list(csv.DictReader(handle))
    reference = {
        (row["source_id"], row["path"], row["label"]): row["prediction"]
        for row in reference_rows
    }
    keys = [(row["source_id"], row["path"], row["label"]) for row in rows]
    if len(reference) != len(reference_rows) or reference.keys() != set(keys):
        raise ValueError("Сохранённые прогнозы относятся к другому составу validation")
    expected = np.asarray([reference[key] for key in keys])
    return {
        "path": str(path),
        "matched_sources": len(keys),
        "changed_prediction_count": int(np.count_nonzero(expected != predicted)),
        "saved_macro_f1": measure([row["label"] for row in rows], expected)["macro_f1"],
    }


def evaluate_robustness(
    checkpoint_path: Path,
    data_root: Path,
    split: Path,
    output_dir: Path,
    batch_size: int,
    threads: int,
    reference_predictions: Path | None = None,
) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    split_hash = hashlib.sha256(split.read_bytes()).hexdigest()
    if checkpoint["split_sha256"] != split_hash:
        raise ValueError("SHA-256 split.csv не совпадает с checkpoint")
    if checkpoint["labels"] != list(LABELS):
        raise ValueError("Порядок классов checkpoint не совпадает с текущим кодом")
    rows = load_split(split)["validation"]
    if len({row["source_id"] for row in rows}) != len(rows):
        raise ValueError("В validation ожидается один вариант каждого исходного снимка")
    preprocessing = checkpoint.get("preprocessing") or legacy_preprocessing(
        checkpoint["image_size"]
    )
    fill = tuple(round(float(value) * 255) for value in preprocessing["mean"])
    torch.set_num_threads(threads)
    model = build_model(checkpoint["model_name"], len(LABELS), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    targets = np.asarray([row["label"] for row in rows])
    labels = np.asarray(LABELS)
    metrics_by_condition = {}
    prediction_rows = []
    for condition in CONDITIONS:
        images = ValidationImages(rows, data_root, preprocessing, condition, fill)
        started = time.perf_counter()
        probabilities = predict(model, images, batch_size)
        predictions = labels[probabilities.argmax(axis=1)]
        correct = predictions == targets
        if condition == "original":
            original_predictions = predictions
            original_correct = correct
        metrics = measure(targets.tolist(), predictions)
        metrics.update(
            inference_seconds=time.perf_counter() - started,
            mean_max_softmax_probability=float(probabilities.max(axis=1).mean()),
            changed_prediction_count=int(
                np.count_nonzero(predictions != original_predictions)
            ),
            original_correct_now_wrong=int(
                np.count_nonzero(original_correct & ~correct)
            ),
            original_wrong_now_correct=int(
                np.count_nonzero(~original_correct & correct)
            ),
        )
        metrics_by_condition[condition] = metrics
        metrics["macro_f1_delta"] = (
            metrics["macro_f1"] - metrics_by_condition["original"]["macro_f1"]
        )
        print(
            f"{condition}: macro-F1={metrics['macro_f1']:.6f}",
            file=sys.stderr,
            flush=True,
        )
        for row, prediction, scores in zip(
            rows, predictions, probabilities, strict=True
        ):
            prediction_rows.append(
                {
                    "condition": condition,
                    "path": row["path"],
                    "source_id": row["source_id"],
                    "label": row["label"],
                    "prediction": prediction,
                    **dict(
                        zip(
                            (f"probability_{label}" for label in LABELS),
                            scores.tolist(),
                            strict=True,
                        )
                    ),
                }
            )

    comparison = None
    if reference_predictions is not None:
        comparison = compare_predictions(
            reference_predictions, rows, original_predictions
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "validation_probabilities.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    write_examples(rows, data_root, output_dir, fill, preprocessing["image_size"])
    result = {
        "partition": "validation",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "checkpoint_epoch": checkpoint["epoch"],
        "model": checkpoint["model_name"],
        "split_sha256": split_hash,
        "split": str(split),
        "device": "cpu",
        "torch_version": str(torch.__version__),
        "torchvision_version": torchvision.__version__,
        "pillow_version": pillow_version,
        "threads": threads,
        "batch_size": batch_size,
        "preprocessing": preprocessing,
        "perturbations": CONDITIONS,
        "perturbation_fill_rgb": fill,
        "geometry_rounding": "perimeter widths floor; central crop dimensions round; odd excess removed at right/bottom",
        "reference_prediction_comparison": comparison,
        "metrics": metrics_by_condition,
    }
    (output_dir / "validation_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--reference-predictions", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("--batch-size и --threads должны быть больше нуля")
    evaluate_robustness(
        args.checkpoint,
        args.data_root,
        args.split,
        args.output_dir,
        args.batch_size,
        args.threads,
        args.reference_predictions,
    )


if __name__ == "__main__":
    main()
