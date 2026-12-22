import numpy as np
import pandas as pd
import pytest
from PIL import Image

from nail_nir.analysis import aligned_predictions, bootstrap_scores, image_quality
from nail_nir.baseline import measure
from nail_nir.data import LABELS


def test_paired_bootstrap_matches_saved_metric_and_preserves_pairing():
    truth = np.repeat(LABELS, 4)
    predicted = truth.copy()
    predicted[[0, 4, 8]] = LABELS[-1]
    predictions = pd.DataFrame(
        {"first": predicted, "copy": predicted, "perfect": truth}
    )

    observed, samples = bootstrap_scores(truth, predictions, repeats=1000, seed=42)
    _, repeated = bootstrap_scores(truth, predictions, repeats=1000, seed=42)

    assert observed["first"] == pytest.approx(
        measure(truth.tolist(), predicted)["macro_f1"]
    )
    assert np.unique(samples["first"]).size > 1
    np.testing.assert_array_equal(samples["first"], samples["copy"])
    np.testing.assert_array_equal(samples["first"], repeated["first"])
    np.testing.assert_array_equal(samples["perfect"], np.ones(1000))


def test_prediction_matching_checks_identity_even_when_label_is_unchanged(tmp_path):
    expected = pd.DataFrame(
        {"path": ["first.jpg", "second.jpg"], "label": [LABELS[0]] * 2},
        index=pd.Index(["a", "b"], name="source_id"),
    )
    predictions = expected.assign(prediction=[LABELS[1], LABELS[0]]).iloc[::-1]
    path = tmp_path / "predictions.csv"
    predictions.to_csv(path)
    assert aligned_predictions(path, expected).tolist() == [LABELS[1], LABELS[0]]

    predictions["path"] = predictions["path"].iloc[::-1].to_numpy()
    predictions.to_csv(path)
    with pytest.raises(ValueError, match="Пути или метки"):
        aligned_predictions(path, expected)

    pd.concat([predictions, predictions.iloc[[0]]]).to_csv(path)
    with pytest.raises(ValueError, match="duplicate keys"):
        aligned_predictions(path, expected)


def test_image_quality_distinguishes_border_from_center_residual():
    white = np.full((40, 40), 200, dtype=np.uint8)
    black_border = np.pad(white[4:-4, 4:-4], 4)
    pattern = white.copy()
    rng = np.random.default_rng(42)
    pattern[4:-4, 4:-4] = rng.integers(30, 240, (32, 32))

    clean = image_quality(Image.fromarray(white))
    border = image_quality(Image.fromarray(black_border))
    rough = image_quality(Image.fromarray(pattern))

    assert clean["brightness"] == 200 and border["brightness"] < clean["brightness"]
    assert clean["black_edge_fraction"] == 0 and border["black_edge_fraction"] == 1
    assert clean["hf_sigma"] == border["hf_sigma"] == 0 < rough["hf_sigma"]
    assert clean["laplacian_variance"] == border["laplacian_variance"] == 0
    assert rough["laplacian_variance"] > 0
