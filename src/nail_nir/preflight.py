"""Проверка окружения, CUDA и точного совпадения локального датасета с манифестом."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import torch
import torchvision

from nail_nir.data import load_split, read_csv


def check_data(data_root: Path, manifest_path: Path, split_path: Path) -> dict:
    if not data_root.is_dir():
        raise FileNotFoundError(
            f"Нет датасета: {data_root}. Скопируйте папки train и validation в data/raw."
        )
    rows = read_csv(manifest_path)
    if not rows:
        raise ValueError(f"Манифест датасета пуст: {manifest_path}")
    expected_paths = {row["path"] for row in rows}
    actual_paths = {
        path.relative_to(data_root).as_posix() for path in data_root.rglob("*.jpg")
    }
    missing = sorted(expected_paths - actual_paths)
    extra = sorted(actual_paths - expected_paths)
    if missing or extra:
        raise ValueError(
            f"Состав датасета отличается от манифеста: отсутствуют {missing[:3]}, "
            f"лишние {extra[:3]} (показаны первые три)."
        )
    for row in rows:
        path = data_root / Path(row["path"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row["sha256"]:
            raise ValueError(
                f"Файл {path} отличается от проверенной версии датасета. "
                "Скопируйте исходный архив версии 1 без изменения изображений."
            )
    partitions = load_split(split_path)
    selected_paths = {row["path"] for group in partitions.values() for row in group}
    if not selected_paths <= expected_paths:
        raise ValueError("В split.csv есть файлы, отсутствующие в images.csv")
    return {
        "images": len(rows),
        "train_images": len(partitions["train"]),
        "validation_images": len(partitions["validation"]),
        "test_images": len(partitions["test"]),
        "images_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
    }


def check_cuda(require_cuda: bool) -> dict:
    available = torch.cuda.is_available()
    if require_cuda and not available:
        raise RuntimeError(
            "CUDA недоступна. Проверьте драйвер NVIDIA, установленную RTX 5070 Ti "
            "и то, что uv sync выполнен с --extra gpu."
        )
    result = {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": available,
    }
    if available:
        matrix = torch.ones((64, 64), device="cuda")
        _ = matrix @ matrix
        torch.cuda.synchronize()
        result["gpu_name"] = torch.cuda.get_device_name(0)
        result["gpu_compute_capability"] = list(torch.cuda.get_device_capability(0))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/images.csv"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/split.csv"))
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    result = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        **check_data(args.data_root, args.manifest, args.split),
        **check_cuda(args.require_cuda),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
