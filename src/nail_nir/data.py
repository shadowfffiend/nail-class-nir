"""Аудит изображений и воспроизводимое разделение по исходным снимкам."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

IMAGE_FIELDS = (
    "path",
    "source_split",
    "label",
    "source_id",
    "width",
    "height",
    "sha256",
    "phash",
)
LABELS = (
    "Acral_Lentiginous_Melanoma",
    "Healthy_Nail",
    "Onychogryphosis",
    "blue_finger",
    "clubbing",
    "pitting",
)
SPLIT_FIELDS = ("path", "label", "source_id", "split")
ROBOFLOW_NAME = re.compile(r"^(?P<source>.+)\.rf\.[0-9a-f]{32}\.jpg$", re.IGNORECASE)


def source_id_from_name(filename: str) -> str:
    """Return the pre-augmentation filename encoded in a Roboflow export."""
    match = ROBOFLOW_NAME.fullmatch(filename)
    if match is None:
        raise ValueError(
            f"Неожиданное имя файла без суффикса '.rf.<hash>.jpg': {filename}"
        )
    return match.group("source").casefold()


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Не найден манифест: {path}. Сначала выполните audit.")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_split(path: Path) -> dict[str, list[dict[str, str]]]:
    """Load a split manifest and reject source leakage across partitions."""
    rows = read_csv(path)
    partitions: dict[str, list[dict[str, str]]] = {
        name: [] for name in ("train", "validation", "test")
    }
    for row in rows:
        split = row["split"]
        if split not in partitions:
            raise ValueError(f"Неизвестный split '{split}' в {path}")
        if row["label"] not in LABELS:
            raise ValueError(f"Неизвестный класс '{row['label']}' в {path}")
        partitions[split].append(row)
    if any(not group for group in partitions.values()):
        raise ValueError(f"В {path} должны присутствовать train, validation и test")
    source_sets = {
        name: {row["source_id"] for row in group} for name, group in partitions.items()
    }
    pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    if any(source_sets[a] & source_sets[b] for a, b in pairs):
        raise ValueError(f"В {path} исходный снимок попал в несколько выборок")
    return partitions


def find_close_cross_source_pairs(
    rows: list[dict], distance_limit: int = 4
) -> tuple[int, list[dict]]:
    """Flag possible duplicate images whose filenames do not reveal shared origin."""
    entries = [(int(row["phash"], 16), row["source_id"], row["path"]) for row in rows]
    count = 0
    examples: list[dict] = []
    for index, (left_hash, left_source, left_path) in enumerate(entries):
        for right_hash, right_source, right_path in entries[index + 1 :]:
            if left_source == right_source:
                continue
            distance = (left_hash ^ right_hash).bit_count()
            if distance <= distance_limit:
                count += 1
                if len(examples) < 20:
                    examples.append(
                        {
                            "left": left_path,
                            "right": right_path,
                            "phash_distance": distance,
                        }
                    )
    return count, examples


def audit(data_root: Path, output_dir: Path) -> dict:
    if not data_root.is_dir():
        raise FileNotFoundError(f"Не найдена папка с изображениями: {data_root}")

    paths = sorted(data_root.rglob("*.jpg"))
    if not paths:
        raise ValueError(f"В папке {data_root} не найдены JPEG-файлы")

    rows: list[dict] = []
    for path in paths:
        relative = path.relative_to(data_root)
        if len(relative.parts) != 3:
            raise ValueError(
                f"Ожидается структура split/class/file.jpg, найдено: {relative}"
            )
        source_split, label, _ = relative.parts
        try:
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                perceptual_hash = str(imagehash.phash(image))
        except (OSError, UnidentifiedImageError) as error:
            raise ValueError(
                f"Не удалось прочитать изображение {path}: {error}"
            ) from error
        rows.append(
            {
                "path": relative.as_posix(),
                "source_split": source_split,
                "label": label,
                "source_id": source_id_from_name(path.name),
                "width": width,
                "height": height,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "phash": perceptual_hash,
            }
        )

    by_source: dict[str, list[dict]] = defaultdict(list)
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_source[row["source_id"]].append(row)
        by_hash[row["sha256"]].append(row)

    conflicting_sources = [
        source
        for source, group in by_source.items()
        if len({r["label"] for r in group}) > 1
    ]
    if conflicting_sources:
        raise ValueError(
            "Одно базовое имя встречается в разных классах: "
            + ", ".join(conflicting_sources[:5])
        )

    close_count, close_examples = find_close_cross_source_pairs(rows)
    exact_cross_source = sum(
        len({r["source_id"] for r in group}) > 1 for group in by_hash.values()
    )
    counts = Counter((row["source_split"], row["label"]) for row in rows)
    group_counts = Counter(group[0]["label"] for group in by_source.values())
    summary = {
        "source_url": "https://www.kaggle.com/datasets/nikhilgurav21/nail-disease-detection-dataset",
        "kaggle_version": 1,
        "image_count": len(rows),
        "source_count": len(by_source),
        "image_size_counts": dict(
            Counter(f"{row['width']}x{row['height']}" for row in rows)
        ),
        "images_by_source_split_and_class": {
            f"{split}/{label}": count
            for (split, label), count in sorted(counts.items())
        },
        "sources_by_class": dict(sorted(group_counts.items())),
        "sources_in_multiple_original_splits": sum(
            len({r["source_split"] for r in group}) > 1 for group in by_source.values()
        ),
        "exact_duplicate_hashes_across_sources": exact_cross_source,
        "close_phash_pairs_across_sources_distance_at_most_4": close_count,
        "close_phash_pair_examples": close_examples,
        "patient_identifiers_available": False,
    }
    write_csv(output_dir / "images.csv", IMAGE_FIELDS, rows)
    (output_dir / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def create_split(manifest_path: Path, output_dir: Path, seed: int = 42) -> dict:
    rows = read_csv(manifest_path)
    if not rows:
        raise ValueError(f"Манифест пуст: {manifest_path}")
    if all("sha256" in row for row in rows):
        sources_by_hash: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            sources_by_hash[row["sha256"]].add(row["source_id"])
        if any(len(sources) > 1 for sources in sources_by_hash.values()):
            raise ValueError(
                "Есть точные дубликаты с разными базовыми именами; проверьте audit_summary.json"
            )
    if all("phash" in row for row in rows):
        close_count, _ = find_close_cross_source_pairs(rows)
        if close_count:
            raise ValueError(
                f"Найдены {close_count} визуально близких пар с разными базовыми именами; "
                "проверьте audit_summary.json до разделения"
            )
    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_source[row["source_id"]].append(row)
    for source, group in by_source.items():
        if len({row["label"] for row in group}) != 1:
            raise ValueError(f"Разные классы у вариантов исходного снимка: {source}")

    sources = sorted(by_source)
    labels = [by_source[source][0]["label"] for source in sources]
    if min(Counter(labels).values()) < 4:
        raise ValueError(
            "Для стратифицированного train/validation/test нужно хотя бы 4 исходных снимка каждого класса"
        )
    train_sources, holdout_sources, _, holdout_labels = train_test_split(
        sources, labels, test_size=0.30, random_state=seed, stratify=labels
    )
    validation_sources, test_sources = train_test_split(
        holdout_sources,
        test_size=0.50,
        random_state=seed,
        stratify=holdout_labels,
    )
    assignments = {source: "train" for source in train_sources}
    assignments.update({source: "validation" for source in validation_sources})
    assignments.update({source: "test" for source in test_sources})

    selected: list[dict] = []
    for source in sources:
        group = sorted(by_source[source], key=lambda row: row["path"])
        split = assignments[source]
        chosen = group if split == "train" else group[:1]
        selected.extend(
            {
                "path": row["path"],
                "label": row["label"],
                "source_id": source,
                "split": split,
            }
            for row in chosen
        )
    selected.sort(
        key=lambda row: (row["split"], row["label"], row["source_id"], row["path"])
    )
    write_csv(output_dir / "split.csv", SPLIT_FIELDS, selected)

    source_counts = Counter(
        (assignments[source], by_source[source][0]["label"]) for source in sources
    )
    image_counts = Counter((row["split"], row["label"]) for row in selected)
    summary = {
        "seed": seed,
        "source_count": len(sources),
        "selected_image_count": len(selected),
        "excluded_held_out_variants": len(rows) - len(selected),
        "rule": "70/15/15 stratified by source_id; all training variants; one lexicographically first image per validation/test source",
        "sources_by_split_and_class": {
            f"{split}/{label}": count
            for (split, label), count in sorted(source_counts.items())
        },
        "images_by_split_and_class": {
            f"{split}/{label}": count
            for (split, label), count in sorted(image_counts.items())
        },
    }
    (output_dir / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit_parser = commands.add_parser(
        "audit", help="Проверить изображения и сохранить манифест"
    )
    audit_parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    audit_parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    split_parser = commands.add_parser("split", help="Разделить исходные снимки")
    split_parser.add_argument(
        "--manifest", type=Path, default=Path("data/splits/images.csv")
    )
    split_parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    split_parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "audit":
        result = audit(args.data_root, args.output_dir)
    else:
        result = create_split(args.manifest, args.output_dir, args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
