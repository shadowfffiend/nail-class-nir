"""Классические ориентиры качества: DummyClassifier и признаки + SVM."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import sklearn
from PIL import Image, ImageOps
from skimage.color import rgb2hsv
from skimage.feature import hog, local_binary_pattern
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from nail_nir.data import LABELS, load_split

IMAGE_SIZE = 64


def image_features(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as image:
            rgb_image = image.convert("RGB").resize(
                (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
            )
            rgb = np.asarray(rgb_image)
            grayscale = np.asarray(ImageOps.grayscale(rgb_image))
    except OSError as error:
        raise ValueError(f"Не удалось извлечь признаки из {path}: {error}") from error

    shape = hog(
        grayscale,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        feature_vector=True,
    )
    texture = local_binary_pattern(grayscale, P=8, R=1, method="uniform")
    texture_hist, _ = np.histogram(texture, bins=np.arange(11), density=False)
    texture_hist = texture_hist / texture_hist.sum()
    hsv = rgb2hsv(rgb)
    color_hist = [
        np.histogram(hsv[:, :, channel], bins=16, range=(0, 1))[0] / (IMAGE_SIZE**2)
        for channel in range(3)
    ]
    return np.concatenate([shape, texture_hist, *color_hist]).astype(np.float32)


def feature_matrix(rows: list[dict[str, str]], data_root: Path) -> np.ndarray:
    features = []
    for row in rows:
        image_path = data_root / Path(row["path"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Файл из манифеста не найден: {image_path}")
        features.append(image_features(image_path))
    return np.stack(features)


def measure(y_true: list[str], y_pred: np.ndarray) -> dict:
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    recalls = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {
        "sample_count": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, labels=LABELS, average="macro", zero_division=0
        ),
        "per_class_recall": dict(zip(LABELS, recalls.tolist(), strict=True)),
        "labels": list(LABELS),
        "confusion_matrix": matrix.tolist(),
    }


def write_predictions(
    path: Path, rows: list[dict[str, str]], predictions: np.ndarray
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("path", "source_id", "label", "prediction")
        )
        writer.writeheader()
        for row, prediction in zip(rows, predictions, strict=True):
            writer.writerow(
                {
                    "path": row["path"],
                    "source_id": row["source_id"],
                    "label": row["label"],
                    "prediction": prediction,
                }
            )


def train(data_root: Path, split_path: Path, output_dir: Path) -> dict:
    partitions = load_split(split_path)
    train_rows, validation_rows = partitions["train"], partitions["validation"]
    y_train = [row["label"] for row in train_rows]
    y_validation = [row["label"] for row in validation_rows]
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    x_train = feature_matrix(train_rows, data_root)
    x_validation = feature_matrix(validation_rows, data_root)
    feature_seconds = time.perf_counter() - start

    variants_per_source = Counter(row["source_id"] for row in train_rows)
    source_weights = np.asarray(
        [1.0 / variants_per_source[row["source_id"]] for row in train_rows]
    )
    estimators = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "hog_lbp_hsv_svm": make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf")),
    }
    results = {}
    for name, estimator in estimators.items():
        started = time.perf_counter()
        if name == "dummy":
            estimator.fit(x_train, y_train)
        else:
            estimator.fit(x_train, y_train, svc__sample_weight=source_weights)
        fit_seconds = time.perf_counter() - started
        predictions = estimator.predict(x_validation)
        model_dir = output_dir / name
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(estimator, model_dir / "model.joblib")
        write_predictions(
            model_dir / "validation_predictions.csv", validation_rows, predictions
        )
        metrics = measure(y_validation, predictions)
        metrics["fit_seconds"] = fit_seconds
        (model_dir / "validation_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        results[name] = {
            "macro_f1": metrics["macro_f1"],
            "accuracy": metrics["accuracy"],
            "fit_seconds": fit_seconds,
        }

    metadata = {
        "python_version": sys.version.split()[0],
        "scikit_learn_version": sklearn.__version__,
        "feature_image_size": IMAGE_SIZE,
        "feature_count": int(x_train.shape[1]),
        "train_image_count": len(train_rows),
        "train_source_count": len(variants_per_source),
        "validation_source_count": len(validation_rows),
        "feature_extraction_seconds": feature_seconds,
        "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "images_manifest_sha256": hashlib.sha256(
            (split_path.parent / "images.csv").read_bytes()
        ).hexdigest(),
        "uv_lock_sha256": hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
        "source_weight_rule": "each source has total training weight 1",
        "models": results,
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def evaluate_test(data_root: Path, split_path: Path, output_dir: Path) -> dict:
    test_rows = load_split(split_path)["test"]
    x_test = feature_matrix(test_rows, data_root)
    y_test = [row["label"] for row in test_rows]
    results = {}
    for name in ("dummy", "hog_lbp_hsv_svm"):
        model_dir = output_dir / name
        model_path = model_dir / "model.joblib"
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Нет обученной модели: {model_path}. Сначала выполните train."
            )
        estimator = joblib.load(model_path)
        predictions = estimator.predict(x_test)
        metrics = measure(y_test, predictions)
        (model_dir / "test_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        write_predictions(model_dir / "test_predictions.csv", test_rows, predictions)
        results[name] = {
            "macro_f1": metrics["macro_f1"],
            "accuracy": metrics["accuracy"],
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "final-test"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/split.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/baseline"))
    args = parser.parse_args()
    if args.command == "train":
        result = train(args.data_root, args.split, args.output_dir)
    else:
        result = evaluate_test(args.data_root, args.split, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
