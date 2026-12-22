"""Подбор C и gamma для HOG/LBP/HSV + SVM на validation."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import time
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import sklearn
from PIL import __version__ as pillow_version
from skimage import __version__ as skimage_version
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from nail_nir.baseline import (
    IMAGE_SIZE,
    feature_matrix,
    image_features,
    measure,
    write_predictions,
)
from nail_nir.data import load_split


def cached_features(
    rows: list[dict[str, str]], data_root: Path, cache: Path
) -> tuple[np.ndarray, bool]:
    signature = hashlib.sha256(inspect.getsource(image_features).encode())
    signature.update(
        f"{IMAGE_SIZE}/{np.__version__}/{pillow_version}/{skimage_version}".encode()
    )
    for row in rows:
        signature.update(row["path"].encode())
        signature.update(
            hashlib.sha256((data_root / row["path"]).read_bytes()).digest()
        )
    key = signature.hexdigest()
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            if saved["key"].item() == key:
                return saved["features"], True
    features = feature_matrix(rows, data_root)
    with NamedTemporaryFile(dir=cache.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez_compressed(handle, key=key, features=features)
            handle.close()
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)
    return features, False


def search(data_root: Path, split: Path, output_dir: Path, threads: int) -> dict:
    partitions = load_split(split)
    train, validation = partitions["train"], partitions["validation"]
    if len({row["source_id"] for row in validation}) != len(validation):
        raise ValueError("В validation ожидается один вариант каждого исходного снимка")
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    x_train, train_cache_hit = cached_features(
        train, data_root, output_dir / "train_features.npz"
    )
    x_validation, validation_cache_hit = cached_features(
        validation, data_root, output_dir / "validation_features.npz"
    )
    feature_seconds = time.perf_counter() - started
    sources = Counter(row["source_id"] for row in train)
    weights = np.array([1 / sources[row["source_id"]] for row in train])
    y_train = [row["label"] for row in train]
    y_validation = [row["label"] for row in validation]

    records = []
    best_score = -1.0
    with threadpool_limits(limits=threads):
        scaler = StandardScaler()
        train_scaled = np.asarray(scaler.fit_transform(x_train), dtype=np.float64)
        validation_scaled = np.asarray(scaler.transform(x_validation), dtype=np.float64)
        variance = train_scaled.var()
        gamma_scale = 1.0 / (train_scaled.shape[1] * variance) if variance else 1.0

        # First candidate reproduces the baseline and wins exact ties against changes.
        for c, multiplier in product((1.0, 0.1, 10.0), (1.0, 0.1, 10.0)):
            gamma = "scale" if multiplier == 1.0 else gamma_scale * multiplier
            estimator = SVC(C=c, gamma=gamma, kernel="rbf")
            started = time.perf_counter()
            estimator.fit(train_scaled, y_train, sample_weight=weights)
            fit_seconds = time.perf_counter() - started
            predictions = estimator.predict(validation_scaled)
            metrics = measure(y_validation, predictions)
            record = {
                "C": c,
                "gamma": gamma,
                "gamma_effective": gamma_scale * multiplier,
                "gamma_scale_multiplier": multiplier,
                "fit_seconds": fit_seconds,
                "metrics": metrics,
            }
            records.append(record)
            print(
                f"C={c:g}, gamma={multiplier:g}×scale: macro-F1={metrics['macro_f1']:.6f}",
                file=sys.stderr,
                flush=True,
            )
            if metrics["macro_f1"] > best_score:
                best_score = metrics["macro_f1"]
                best_record = record
                best_model = make_pipeline(scaler, estimator)
                best_predictions = predictions

    np.testing.assert_array_equal(best_model.predict(x_validation), best_predictions)
    joblib.dump(best_model, output_dir / "model.joblib")
    write_predictions(
        output_dir / "validation_predictions.csv", validation, best_predictions
    )
    result = {
        "partition": "validation",
        "split_sha256": hashlib.sha256(split.read_bytes()).hexdigest(),
        "python_version": sys.version.split()[0],
        "scikit_learn_version": sklearn.__version__,
        "feature_image_size": IMAGE_SIZE,
        "feature_count": int(x_train.shape[1]),
        "feature_seconds": feature_seconds,
        "cache_hits": {"train": train_cache_hit, "validation": validation_cache_hit},
        "threads": threads,
        "training_image_count": len(train),
        "training_source_count": len(sources),
        "source_weight_rule": "1 / training variants of the source",
        "gamma_scale": gamma_scale,
        "selection_rule": "highest validation macro-F1, first candidate on exact tie",
        "best": best_record,
        "candidates": records,
    }
    (output_dir / "grid_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/split.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должен быть больше нуля")
    result = search(args.data_root, args.split, args.output_dir, args.threads)
    print(json.dumps(result["best"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
