"""Оценка сохранённой нейросетевой модели на validation или итоговом test."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from nail_nir.baseline import measure, write_predictions
from nail_nir.data import LABELS, load_split
from nail_nir.models import build_model
from nail_nir.preprocessing import legacy_preprocessing
from nail_nir.train import NailDataset, run_epoch


def evaluate(
    checkpoint_path: Path,
    data_root: Path,
    split_path: Path,
    partition: str,
    batch_size: int,
) -> dict:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Не найден checkpoint: {checkpoint_path}")
    if not data_root.is_dir():
        raise FileNotFoundError(f"Не найдена папка с изображениями: {data_root}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    if checkpoint["split_sha256"] != split_hash:
        raise ValueError(
            "Checkpoint обучен на другом split.csv; итоговая оценка некорректна"
        )
    if checkpoint["labels"] != list(LABELS):
        raise ValueError("Порядок классов в checkpoint не совпадает с текущим кодом")
    rows = load_split(split_path)[partition]
    preprocessing = checkpoint.get(
        "preprocessing", legacy_preprocessing(checkpoint["image_size"])
    )
    dataset = NailDataset(rows, data_root, preprocessing, training=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(checkpoint["model_name"], len(LABELS), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    loss, truth, prediction = run_epoch(
        model, loader, nn.CrossEntropyLoss(), device, None, None, False, 0
    )
    y_true = [LABELS[index] for index in truth]
    y_pred = np.asarray([LABELS[index] for index in prediction])
    metrics = measure(y_true, y_pred)
    metrics["loss"] = loss
    metrics["checkpoint"] = str(checkpoint_path)
    metrics["checkpoint_epoch"] = checkpoint["epoch"]
    metrics["split_sha256"] = split_hash
    metrics["partition"] = partition
    output_dir = checkpoint_path.parent / f"evaluation_{partition}"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_predictions(output_dir / "predictions.csv", rows, y_pred)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/split.csv"))
    parser.add_argument(
        "--partition", choices=("validation", "test"), default="validation"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size должен быть больше нуля")
    result = evaluate(
        args.checkpoint, args.data_root, args.split, args.partition, args.batch_size
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
