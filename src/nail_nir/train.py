"""Обучение CNN и Transformer на общем разделении с записью в MLflow."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import hydra
import mlflow
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from nail_nir.baseline import measure, write_predictions
from nail_nir.data import LABELS, load_split
from nail_nir.models import build_model
from nail_nir.preprocessing import build_transform
from nail_nir.provenance import code_sha256, read_code_snapshot


class NailDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        data_root: Path,
        preprocessing: dict,
        training: bool,
    ) -> None:
        self.rows = rows
        self.data_root = data_root
        self.label_to_index = {label: index for index, label in enumerate(LABELS)}
        self.transform = build_transform(preprocessing, training=training)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        path = self.data_root / Path(row["path"])
        try:
            with Image.open(path) as image:
                tensor = self.transform(image.convert("RGB"))
        except OSError as error:
            raise ValueError(
                f"Не удалось загрузить изображение {path}: {error}"
            ) from error
        return tensor, self.label_to_index[row["label"]]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def build_train_sampler(
    source_ids: list[str], sampling: str, seed: int
) -> WeightedRandomSampler | None:
    if sampling == "images":
        return None
    if sampling != "sources":
        raise ValueError(f"Неизвестный train.sampling={sampling!r}. Ожидается images или sources")
    counts = Counter(source_ids)
    return WeightedRandomSampler(
        [1.0 / counts[source_id] for source_id in source_ids],
        num_samples=len(source_ids),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
    max_batches: int,
) -> tuple[float, list[int], list[int]]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0
    targets_all: list[int] = []
    predictions_all: list[int] = []
    for batch_index, (images, targets) in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)
            if training:
                if scaler is None:
                    loss.backward()
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        targets_all.extend(targets.cpu().tolist())
        predictions_all.extend(logits.argmax(dim=1).cpu().tolist())
    if total_samples == 0:
        raise ValueError("DataLoader не вернул ни одного изображения")
    return total_loss / total_samples, targets_all, predictions_all


@hydra.main(version_base=None, config_path="../../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    source_code_sha256 = code_sha256(read_code_snapshot(Path(to_absolute_path("."))))
    expected_code_sha256 = os.environ.get("NAIL_EXPECT_CODE_SHA256")
    if expected_code_sha256 and source_code_sha256 != expected_code_sha256:
        raise ValueError(f"Исходники обучения изменились: SHA-256 {source_code_sha256}")
    resolved_config = OmegaConf.to_container(cfg, resolve=True)
    split_path = Path(to_absolute_path(cfg.data.split))
    data_root = Path(to_absolute_path(cfg.data.root))
    if not data_root.is_dir():
        raise FileNotFoundError(f"Папка с данными не найдена: {data_root}")
    partitions = load_split(split_path)
    preprocessing = OmegaConf.to_container(cfg.preprocessing, resolve=True)
    seed_everything(int(cfg.train.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if os.environ.get("NAIL_REQUIRE_CUDA") == "1" and device.type != "cuda":
        raise RuntimeError(
            "CUDA недоступна: обучение на Windows-ПК остановлено до запуска на CPU. "
            "Проверьте драйвер NVIDIA и установку окружения uv с --extra gpu."
        )
    use_amp = device.type == "cuda" and bool(cfg.train.amp)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tracking_db = Path(to_absolute_path("artifacts/mlflow.db"))
    tracking_db.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.as_posix()}")
    mlflow.set_experiment(str(cfg.experiment))

    train_dataset = NailDataset(
        partitions["train"], data_root, preprocessing, training=True
    )
    validation_dataset = NailDataset(
        partitions["validation"], data_root, preprocessing, training=False
    )
    source_ids = [row["source_id"] for row in train_dataset.rows]
    train_sources = len(set(source_ids))
    sampling = str(cfg.train.sampling)
    train_sampler = build_train_sampler(source_ids, sampling, int(cfg.train.seed))
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(cfg.model.batch_size),
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=int(cfg.train.num_workers),
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(int(cfg.train.seed)),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(cfg.model.batch_size),
        shuffle=False,
        num_workers=int(cfg.train.num_workers),
        pin_memory=device.type == "cuda",
    )
    label_smoothing = float(cfg.train.label_smoothing)
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("train.label_smoothing должен быть в диапазоне [0, 1)")
    model = build_model(str(cfg.model.name), len(LABELS), bool(cfg.model.pretrained))
    model.to(device)
    train_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    validation_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.model.learning_rate),
        weight_decay=float(cfg.train.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    images_manifest_hash = hashlib.sha256(
        (split_path.parent / "images.csv").read_bytes()
    ).hexdigest()
    lock_path = Path(to_absolute_path("uv.lock"))
    lock_hash = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    smoke = bool(cfg.train.max_train_batches or cfg.train.max_validation_batches)
    history = []
    best_f1 = -1.0
    best_epoch = 0
    best_metrics = None
    stale_epochs = 0
    started = time.perf_counter()

    with mlflow.start_run(
        run_name=f"{cfg.trial}-{cfg.model.name}-seed-{cfg.train.seed}"
    ):
        mlflow.log_params(
            {
                "trial": str(cfg.trial),
                "source_revision": str(cfg.source_revision),
                "source_revision_kind": str(cfg.source_revision_kind),
                "source_code_sha256": source_code_sha256,
                "model": str(cfg.model.name),
                "pretrained": bool(cfg.model.pretrained),
                "seed": int(cfg.train.seed),
                "image_size": int(cfg.preprocessing.image_size),
                "batch_size": int(cfg.model.batch_size),
                "learning_rate": float(cfg.model.learning_rate),
                "weight_decay": float(cfg.train.weight_decay),
                "label_smoothing": label_smoothing,
                "sampling": sampling,
                "train_sources": train_sources,
                "train_samples_per_epoch": len(train_dataset),
                "split_sha256": split_hash,
                "images_manifest_sha256": images_manifest_hash,
                "uv_lock_sha256": lock_hash,
                "augmentation_enabled": bool(cfg.preprocessing.augmentation.enabled),
                "horizontal_flip_probability": float(
                    cfg.preprocessing.augmentation.horizontal_flip_probability
                ),
                "rotation_degrees": float(
                    cfg.preprocessing.augmentation.rotation_degrees
                ),
                "brightness": float(cfg.preprocessing.augmentation.brightness),
                "contrast": float(cfg.preprocessing.augmentation.contrast),
                "normalization_mean": ",".join(map(str, preprocessing["mean"])),
                "normalization_std": ",".join(map(str, preprocessing["std"])),
                "smoke": smoke,
                "device": str(device),
            }
        )
        mlflow.log_dict(resolved_config, "config.json")
        for epoch in range(1, int(cfg.train.epochs) + 1):
            train_loss, _, _ = run_epoch(
                model,
                train_loader,
                train_criterion,
                device,
                optimizer,
                scaler,
                use_amp,
                int(cfg.train.max_train_batches),
            )
            validation_loss, true_indexes, predicted_indexes = run_epoch(
                model,
                validation_loader,
                validation_criterion,
                device,
                None,
                None,
                use_amp,
                int(cfg.train.max_validation_batches),
            )
            y_true = [LABELS[index] for index in true_indexes]
            y_pred = np.asarray([LABELS[index] for index in predicted_indexes])
            metrics = measure(y_true, y_pred)
            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_macro_f1": metrics["macro_f1"],
                "validation_accuracy": metrics["accuracy"],
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            history.append(record)
            mlflow.log_metrics(
                {key: value for key, value in record.items() if key != "epoch"},
                step=epoch,
            )
            print(json.dumps(record, ensure_ascii=False), flush=True)
            scheduler.step(metrics["macro_f1"])
            if metrics["macro_f1"] > best_f1:
                best_f1 = metrics["macro_f1"]
                best_epoch = epoch
                best_metrics = metrics
                stale_epochs = 0
                checkpoint = {
                    "model_name": str(cfg.model.name),
                    "pretrained": bool(cfg.model.pretrained),
                    "labels": list(LABELS),
                    "image_size": int(cfg.preprocessing.image_size),
                    "preprocessing": preprocessing,
                    "epoch": epoch,
                    "split_sha256": split_hash,
                    "source_revision": str(cfg.source_revision),
                    "source_revision_kind": str(cfg.source_revision_kind),
                    "source_code_sha256": source_code_sha256,
                    "sampling": sampling,
                    "train_sources": train_sources,
                    "config": resolved_config,
                    "label_smoothing": label_smoothing,
                    "state_dict": model.state_dict(),
                }
                torch.save(checkpoint, output_dir / "best.pt")
                if not smoke:
                    write_predictions(
                        output_dir / "validation_predictions.csv",
                        partitions["validation"],
                        y_pred,
                    )
            else:
                stale_epochs += 1
                if stale_epochs >= int(cfg.train.patience):
                    break

        summary = {
            "trial": str(cfg.trial),
            "source_revision": str(cfg.source_revision),
            "source_revision_kind": str(cfg.source_revision_kind),
            "source_code_sha256": source_code_sha256,
            "model": str(cfg.model.name),
            "seed": int(cfg.train.seed),
            "label_smoothing": label_smoothing,
            "device": str(device),
            "smoke": smoke,
            "best_epoch": best_epoch,
            "best_validation_metrics": best_metrics,
            "duration_seconds": time.perf_counter() - started,
            "train_images": len(train_dataset),
            "train_sources": train_sources,
            "sampling": sampling,
            "train_samples_per_epoch": len(train_dataset),
            "validation_sources": len(validation_dataset),
            "parameter_count": sum(
                parameter.numel() for parameter in model.parameters()
            ),
            "split_sha256": split_hash,
            "images_manifest_sha256": images_manifest_hash,
            "uv_lock_sha256": lock_hash,
            "checkpoint": str(output_dir / "best.pt"),
            "config": resolved_config,
        }
        (output_dir / "history.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        mlflow.log_metric("best_validation_macro_f1", best_f1)
        mlflow.log_metric("best_epoch", best_epoch)
        mlflow.log_metric("duration_seconds", summary["duration_seconds"])
        mlflow.log_artifact(str(output_dir / "summary.json"))
        mlflow.log_artifact(str(output_dir / "history.json"))
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
