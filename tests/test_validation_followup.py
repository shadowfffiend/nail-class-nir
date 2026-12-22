import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nail_nir.data import LABELS
from nail_nir.robustness import compare_predictions, perturb
from nail_nir.svm_search import cached_features


def test_perturbations_preserve_or_replace_expected_regions():
    rgb = np.arange(60 * 40 * 3, dtype=np.uint8).reshape((40, 60, 3))
    image = Image.fromarray(rgb)
    fill = (124, 116, 104)

    np.testing.assert_array_equal(np.asarray(perturb(image, "original", fill)), rgb)
    border_mask = np.asarray(perturb(image, "border_mask_5pct", fill))
    np.testing.assert_array_equal(border_mask[2:-2, 3:-3], rgb[2:-2, 3:-3])
    assert np.all(border_mask[:2] == fill)
    assert np.all(border_mask[:, -3:] == fill)

    center_crop = np.asarray(perturb(image, "center_crop_90pct", fill))
    np.testing.assert_array_equal(center_crop, rgb[2:-2, 3:-3])
    perimeter = np.asarray(perturb(image, "perimeter_only_15pct", fill))
    assert np.all(perimeter[6:-6, 9:-9] == fill)
    np.testing.assert_array_equal(perimeter[:6], rgb[:6])
    np.testing.assert_array_equal(perimeter[:, -9:], rgb[:, -9:])

    impulse = Image.new("RGB", (5, 5), (10, 20, 30))
    impulse.putpixel((2, 2), (200, 190, 180))
    median = perturb(impulse, "median_3", fill)
    assert median.getpixel((2, 2)) == (10, 20, 30)
    assert impulse.getpixel((2, 2)) == (200, 190, 180)


def test_reference_predictions_match_sources_even_if_reordered(tmp_path: Path):
    rows = [
        {"source_id": "a", "path": "a.jpg", "label": LABELS[0]},
        {"source_id": "b", "path": "b.jpg", "label": LABELS[1]},
    ]
    path = tmp_path / "saved.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*rows[0], "prediction"])
        writer.writeheader()
        writer.writerows({**row, "prediction": row["label"]} for row in reversed(rows))

    predicted = np.asarray([LABELS[0], LABELS[0]])
    comparison = compare_predictions(path, rows, predicted)
    assert comparison["matched_sources"] == 2
    assert comparison["changed_prediction_count"] == 1
    with pytest.raises(ValueError, match="другому составу"):
        compare_predictions(path, rows[:1], predicted[:1])


def test_feature_cache_invalidates_when_image_bytes_change(tmp_path: Path):
    image_path = tmp_path / "image.png"
    Image.new("RGB", (8, 8), (255, 0, 0)).save(image_path)
    rows = [{"path": image_path.name}]
    cache = tmp_path / "features.npz"

    first, first_hit = cached_features(rows, tmp_path, cache)
    second, second_hit = cached_features(rows, tmp_path, cache)
    assert not first_hit
    assert second_hit
    np.testing.assert_array_equal(first, second)

    Image.new("RGB", (8, 8), (0, 0, 255)).save(image_path)
    changed, changed_hit = cached_features(rows, tmp_path, cache)
    assert not changed_hit
    assert not np.array_equal(first, changed)
