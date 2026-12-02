"""Проверка того, что Windows-запуск не использует изменённый датасет."""

import hashlib

import pytest

from nail_nir.data import write_csv
from nail_nir.preflight import check_data


def test_preflight_rejects_changed_image(tmp_path):
    data_root = tmp_path / "raw"
    rows = []
    split_rows = []
    for split, label in (
        ("train", "Healthy_Nail"),
        ("validation", "pitting"),
        ("test", "clubbing"),
    ):
        relative = f"{split}/{label}/{label}.jpg"
        path = data_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"first version")
        rows.append(
            {
                "path": relative,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        split_rows.append(
            {
                "path": relative,
                "label": label,
                "source_id": label,
                "split": split,
            }
        )
    manifest = tmp_path / "images.csv"
    split_manifest = tmp_path / "split.csv"
    write_csv(manifest, ("path", "sha256"), rows)
    write_csv(split_manifest, ("path", "label", "source_id", "split"), split_rows)

    assert check_data(data_root, manifest, split_manifest)["images"] == 3
    (data_root / rows[0]["path"]).write_bytes(b"changed version")
    with pytest.raises(ValueError, match="отличается от проверенной версии"):
        check_data(data_root, manifest, split_manifest)
