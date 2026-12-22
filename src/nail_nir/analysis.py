"""Анализ качества изображений и сохранённых предсказаний без обучения."""

from __future__ import annotations

import argparse
import hashlib
import json
from io import BytesIO
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier

from nail_nir.baseline import measure
from nail_nir.data import LABELS, load_split, read_csv

DEFAULT_EXPORT = Path("artifacts/windows_export_2026-12-03")
QUALITY = {
    "brightness": "Яркость, 0–255",
    "black_edge_fraction": "Чёрные пиксели на краях, %",
    "hf_sigma": "Высокочастотный остаток, ед.",
    "laplacian_variance": "Дисперсия лапласиана, ед.²",
}
SHORT_LABEL = dict(zip(LABELS, ("ALM", "Healthy", "Onycho", "blue", "club", "pitting")))
FIRST_GALLERY = {
    "resnet18_aug_on": "ResNet18",
    "efficientnet_b0_lr_3e_4": "EfficientNet-B0",
    "architecture_baseline/swin_t": "Swin-T",
}
POSTTEST_GALLERY = {
    "efficientnet_b0_lr_3e_4": "Eff исходная",
    "architecture_baseline/swin_t": "Swin исходная",
    "posttest_efficientnet_b0_wd_1e_2": "Eff WD",
    "posttest_swin_t_wd_1e_2": "Swin WD",
    "posttest_efficientnet_b0_ls_005": "Eff LS",
    "posttest_swin_t_ls_005": "Swin LS",
}
FIRST_TEST = set(FIRST_GALLERY) | {
    "architecture_baseline/cnn_scratch",
    "dummy",
    "hog_lbp_hsv_svm",
}


def image_quality(image: Image.Image) -> dict[str, float]:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    height, width = gray.shape
    dy, dx = max(1, height // 10), max(1, width // 10)
    if min(height, width) < 8:
        raise ValueError(
            f"Изображение слишком мало для расчёта признаков: {image.size}"
        )
    center = gray[dy:-dy, dx:-dx]
    black_edge = (
        np.count_nonzero(gray[:dy] < 16)
        + np.count_nonzero(gray[-dy:] < 16)
        + np.count_nonzero(gray[dy:-dy, :dx] < 16)
        + np.count_nonzero(gray[dy:-dy, -dx:] < 16)
    )
    even_center = center[: center.shape[0] // 2 * 2, : center.shape[1] // 2 * 2]
    diagonal = (
        even_center[::2, ::2]
        + even_center[1::2, 1::2]
        - even_center[::2, 1::2]
        - even_center[1::2, ::2]
    ) / 2
    laplacian = (
        center[1:-1, :-2]
        + center[1:-1, 2:]
        + center[:-2, 1:-1]
        + center[2:, 1:-1]
        - 4 * center[1:-1, 1:-1]
    )
    return {
        "brightness": float(gray.mean()),
        "black_edge_fraction": black_edge / (gray.size - center.size),
        "hf_sigma": float(np.median(np.abs(diagonal - np.median(diagonal))) / 0.67449),
        "laplacian_variance": float(laplacian.var()),
    }


def save_plot(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path, dpi=140)
    plt.close(figure)


def sample_examples(selected: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    examples = []
    for (split, label), rows in selected.groupby(["split", "label"], sort=True):
        groups = rows.groupby("source_id", sort=True)
        sources = list(groups.groups)
        for source in rng.choice(sources, size=min(3, len(sources)), replace=False):
            variants = groups.get_group(source).sort_values("path")
            variant_index = rng.integers(len(variants))
            examples.append(
                {"split": split, "label": label, **variants.iloc[variant_index]}
            )
    return pd.DataFrame(examples)


def show_image(axis: plt.Axes, data_root: Path, path: str) -> None:
    with Image.open(data_root / path) as image:
        axis.imshow(image.convert("RGB"))
    axis.axis("off")


def write_quality_diagnostic(
    source_quality: pd.DataFrame, output: Path, seed: int
) -> None:
    train = source_quality[source_quality["split"] == "train"]
    metrics = list(QUALITY)
    model = DecisionTreeClassifier(
        max_depth=1, class_weight="balanced", random_state=seed
    )
    model.fit(train[metrics], train["label"] == "Healthy_Nail")
    root = model.tree_
    feature_index = root.feature[0]
    split = None
    if feature_index >= 0:
        split = {
            "feature": metrics[feature_index],
            "threshold": float(root.threshold[0]),
            "left_predicts_healthy": bool(
                model.classes_[root.value[root.children_left[0], 0].argmax()]
            ),
            "right_predicts_healthy": bool(
                model.classes_[root.value[root.children_right[0], 0].argmax()]
            ),
        }
    partitions = {}
    for partition in ("train", "validation"):
        rows = source_quality[source_quality["split"] == partition]
        truth = rows["label"] == "Healthy_Nail"
        predicted = model.predict(rows[metrics])
        partitions[partition] = {
            "source_count": len(rows),
            "balanced_accuracy": balanced_accuracy_score(truth, predicted),
            "confusion_matrix": confusion_matrix(
                truth, predicted, labels=[False, True]
            ).tolist(),
        }
    result = {
        "labels": ["other", "Healthy_Nail"],
        "features": metrics,
        "max_depth": 1,
        "class_weight": "balanced",
        "seed": seed,
        "root_split": split,
        "evaluation": partitions,
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def write_eda(
    data_root: Path, manifest_path: Path, partitions: dict, output: Path, seed: int
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(read_csv(manifest_path)).set_index("path", verify_integrity=True)
    selected = pd.DataFrame(row for rows in partitions.values() for row in rows)
    manifest_rows = raw.loc[selected["path"], ["source_id", "label"]].reset_index(
        drop=True
    )
    if not manifest_rows.equals(selected[["source_id", "label"]]):
        raise ValueError(
            "Split и манифест изображений содержат разные source_id или метки"
        )
    assignments = selected[["source_id", "split", "label"]].drop_duplicates()
    if assignments["source_id"].duplicated().any():
        raise ValueError("Один source_id связан с разными классами")
    raw = raw.reset_index().merge(assignments, on=["source_id", "label"], how="left")
    if raw["split"].isna().any():
        raise ValueError(
            "Для части JPEG из манифеста отсутствует соответствующий source_id в split"
        )

    features = []
    for row in raw.itertuples(index=False):
        content = (data_root / row.path).read_bytes()
        if hashlib.sha256(content).hexdigest() != row.sha256:
            raise ValueError(f"SHA-256 изображения отличается от манифеста: {row.path}")
        with Image.open(BytesIO(content)) as image:
            features.append(image_quality(image))
    raw = pd.concat(
        [raw[["path", "source_id", "split", "label"]], pd.DataFrame(features)], axis=1
    )
    raw["selected"] = raw["path"].isin(selected["path"])
    raw.to_csv(output / "image_quality.csv", index=False)

    keys = ["split", "label", "source_id"]
    groups = raw.groupby(keys, sort=True)
    counts = groups.size().rename("raw_jpegs").to_frame()
    counts["used_jpegs"] = groups["selected"].sum()
    counts.reset_index().to_csv(output / "variants_by_source.csv", index=False)
    counts.groupby(["split", "label", "raw_jpegs", "used_jpegs"]).size().rename(
        "sources"
    ).reset_index().to_csv(output / "variant_distribution.csv", index=False)
    source_quality = (
        raw[raw["selected"]].groupby(keys)[list(QUALITY)].median().reset_index()
    )
    source_quality.to_csv(output / "selected_quality_by_source.csv", index=False)
    write_quality_diagnostic(source_quality, output / "quality_diagnostic.json", seed)
    quality_groups = source_quality.groupby(["split", "label"])[list(QUALITY)]
    quantiles = quality_groups.quantile([0.25, 0.5, 0.75]).rename_axis(
        index=["split", "label", "quantile"]
    )
    quantiles.join(quality_groups.size().rename("source_count")).reset_index().to_csv(
        output / "quality_quantiles_by_class.csv", index=False
    )

    rng = np.random.default_rng(seed)
    examples = sample_examples(selected, rng)
    examples.to_csv(output / "random_examples.csv", index=False)
    for split, rows in examples.groupby("split"):
        fig, axes = plt.subplots(len(LABELS), 3, figsize=(9, 15), layout="constrained")
        fig.suptitle(f"{split} · случайные исходные снимки · seed {seed}")
        for label, axis_row in zip(LABELS, axes, strict=True):
            for axis in axis_row:
                axis.axis("off")
            for axis, row in zip(axis_row, rows[rows["label"] == label].itertuples()):
                show_image(axis, data_root, row.path)
                axis.set_title(
                    SHORT_LABEL[label] + "\n" + row.source_id[:30], fontsize=8
                )
        save_plot(fig, output / f"examples_{split}.png")

    train = selected[selected["split"] == "train"]
    groups = [
        rows for _, rows in train.groupby(["label", "source_id"]) if len(rows) >= 2
    ]
    variant_examples = []
    fig, axes = plt.subplots(len(LABELS), 3, figsize=(9, 15), layout="constrained")
    fig.suptitle(f"train · JPEG одного source_id на строку · seed {seed}")
    for label, axis_row in zip(LABELS, axes, strict=True):
        for axis in axis_row:
            axis.axis("off")
        eligible = [rows for rows in groups if rows["label"].iat[0] == label]
        if eligible:
            rows = eligible[rng.integers(len(eligible))].sort_values("path")
            chosen = rows.iloc[
                rng.choice(len(rows), size=min(3, len(rows)), replace=False)
            ]
            variant_examples.append(chosen)
            for axis, row in zip(axis_row, chosen.itertuples()):
                show_image(axis, data_root, row.path)
                axis.set_title(
                    SHORT_LABEL[label] + "\n" + row.source_id[:30], fontsize=8
                )
    if variant_examples:
        pd.concat(variant_examples).to_csv(
            output / "random_variant_examples.csv", index=False
        )
    save_plot(fig, output / "examples_train_variants.png")

    fig, axes = plt.subplots(
        len(partitions), len(QUALITY), figsize=(15, 8), layout="constrained"
    )
    for split, axis_row in zip(partitions, axes, strict=True):
        for (metric, title), axis in zip(QUALITY.items(), axis_row, strict=True):
            values = [
                source_quality.loc[
                    (source_quality["split"] == split)
                    & (source_quality["label"] == label),
                    metric,
                ]
                * (100 if metric == "black_edge_fraction" else 1)
                for label in LABELS
            ]
            axis.boxplot(
                values,
                tick_labels=[SHORT_LABEL[label] for label in LABELS],
                showfliers=False,
            )
            if metric == "laplacian_variance":
                axis.set_yscale("symlog", linthresh=10)
            axis.tick_params(axis="x", labelrotation=35, labelsize=8)
            axis.set_title(f"{split} · {title}", fontsize=9)
    save_plot(fig, output / "quality_by_class.png")


def aligned_predictions(path: Path, expected: pd.DataFrame) -> pd.Series:
    predictions = pd.DataFrame(read_csv(path)).set_index(
        "source_id", verify_integrity=True
    )
    if set(predictions.index) != set(expected.index):
        raise ValueError(f"Состав source_id в {path} отличается от split")
    predictions = predictions.reindex(expected.index)
    if not predictions[["path", "label"]].equals(expected[["path", "label"]]):
        raise ValueError(f"Пути или метки в {path} отличаются от split")
    if not predictions["prediction"].isin(LABELS).all():
        raise ValueError(f"В {path} есть неизвестные предсказанные классы")
    return predictions["prediction"]


def macro_f1_from_cells(cells: np.ndarray) -> np.ndarray:
    """Cells are flattened confusion matrices with true classes as rows."""
    size = len(LABELS)
    matrix = cells.reshape(*cells.shape[:-1], size, size)
    true_positive = np.diagonal(matrix, axis1=-2, axis2=-1)
    total = matrix.sum(axis=-1) + matrix.sum(axis=-2)
    return np.divide(
        2 * true_positive, total, out=np.zeros_like(total, dtype=float), where=total > 0
    ).mean(axis=-1)


def bootstrap_scores(
    truth: np.ndarray, predictions: pd.DataFrame, repeats: int, seed: int
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Resample the same sources for every model, with observed class counts fixed."""
    labels = {label: index for index, label in enumerate(LABELS)}
    truth = np.asarray([labels[label] for label in truth])
    rng = np.random.default_rng(seed)
    class_rows = [np.flatnonzero(truth == index) for index in range(len(LABELS))]
    indices = np.concatenate(
        [
            rng.choice(rows, size=(repeats, len(rows)), replace=True)
            for rows in class_rows
        ],
        axis=1,
    )
    cell_count = len(LABELS) ** 2
    offsets = np.arange(repeats)[:, None] * cell_count
    observed, bootstrap = {}, {}
    for model in predictions:
        cells = truth * len(LABELS) + predictions[model].map(labels).to_numpy()
        observed[model] = float(
            macro_f1_from_cells(np.bincount(cells, minlength=cell_count))
        )
        resampled = np.bincount(
            (offsets + cells[indices]).ravel(), minlength=repeats * cell_count
        ).reshape(repeats, cell_count)
        bootstrap[model] = macro_f1_from_cells(resampled)
    return observed, bootstrap


def read_metrics(path: Path, split_hash: str | None = None) -> dict:
    metrics = json.loads(path.read_text(encoding="utf-8"))
    if split_hash is not None and metrics["split_sha256"] != split_hash:
        raise ValueError(f"SHA-256 разбиения в {path} отличается от переданного split")
    return metrics


def collect_predictions(
    export: Path, partitions: dict, split_hash: str
) -> tuple[dict, dict, list[dict], dict[str, tuple[Path, int]]]:
    root = export / "artifacts"
    expected = {
        partition: pd.DataFrame(partitions[partition])
        .set_index("source_id", verify_integrity=True)
        .sort_index()
        for partition in ("validation", "test")
    }
    predictions = {
        partition: pd.DataFrame(index=rows.index)
        for partition, rows in expected.items()
    }
    inputs = []
    histories = {}

    for section, pattern in (
        ("neural", "*/*/*/*/summary.json"),
        ("regularization_study", "*/summary.json"),
        ("baseline", "run_summary.json"),
    ):
        for summary_path in sorted((root / section).glob(pattern)):
            summary = read_metrics(summary_path, split_hash)
            if section == "baseline":
                runs = (
                    (
                        model,
                        summary_path.parent / model,
                        f"{model}/validation_metrics.json",
                    )
                    for model in sorted(summary["models"])
                )
            else:
                model = summary["trial"]
                if model == "architecture_baseline":
                    model += "/" + summary["model"]
                runs = [(model, summary_path.parent, summary_path.name)]
                if model in FIRST_TEST | POSTTEST_GALLERY.keys():
                    histories[model] = (
                        summary_path.with_name("history.json"),
                        summary["best_epoch"],
                    )

            for model, run_path, validation_metrics in runs:
                if model in predictions["validation"]:
                    raise ValueError(
                        f"Несколько запусков с одинаковым идентификатором: {model}"
                    )
                for partition, rows in expected.items():
                    if (
                        partition == "test"
                        and model not in FIRST_TEST | POSTTEST_GALLERY.keys()
                    ):
                        continue
                    partition_path = run_path
                    if section == "baseline" or partition == "validation":
                        csv_name = f"{partition}_predictions.csv"
                        if section == "baseline":
                            metrics_path = run_path / f"{partition}_metrics.json"
                        else:
                            metrics_path = run_path / validation_metrics
                        metrics = read_metrics(metrics_path)
                        if section != "baseline":
                            metrics = metrics["best_validation_metrics"]
                    else:
                        partition_path /= "evaluation_test"
                        csv_name = "predictions.csv"
                        metrics = read_metrics(
                            partition_path / "metrics.json", split_hash
                        )
                    path = partition_path / csv_name
                    pred = aligned_predictions(path, rows)
                    scores = measure(rows["label"].tolist(), pred.to_numpy())
                    if metrics["sample_count"] != len(pred) or not np.isclose(
                        metrics["macro_f1"], scores["macro_f1"], rtol=0, atol=1e-12
                    ):
                        raise ValueError(
                            f"Метрики в выгрузке расходятся с предсказаниями: {path}"
                        )
                    predictions[partition][model] = pred
                    inputs.append(
                        {
                            "model": model,
                            "partition": partition,
                            "path": str(path.relative_to(export)),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        }
                    )
    missing_test = FIRST_TEST.union(POSTTEST_GALLERY) - set(predictions["test"])
    if missing_test:
        raise ValueError(
            f"В выгрузке отсутствуют test-предсказания: {sorted(missing_test)}"
        )
    if predictions["validation"].shape[1] != 15:
        raise ValueError("Ожидались validation-предсказания 13 нейросетей, Dummy и SVM")
    return expected, predictions, inputs, histories


def write_curves(
    output: Path, histories: dict[str, tuple[Path, int]], models: dict, title: str
) -> None:
    fig, axes = plt.subplots(
        len(models), 2, figsize=(10, 2.4 * len(models)), layout="constrained"
    )
    fig.suptitle(title)
    for (model, name), (loss, metric) in zip(models.items(), axes, strict=True):
        history_path, best_epoch = histories[model]
        history = pd.DataFrame(read_metrics(history_path))
        best = history.loc[history["epoch"] == best_epoch, "validation_macro_f1"].item()
        loss.plot(history["epoch"], history["train_loss"], label="train")
        loss.plot(history["epoch"], history["validation_loss"], label="validation")
        loss.set_title(f"{name} · loss")
        loss.legend(fontsize=8)
        metric.plot(
            history["epoch"], history["validation_macro_f1"], color="tab:orange"
        )
        metric.scatter(best_epoch, best, color="tab:orange", zorder=3)
        metric.set_title(f"{name} · validation macro-F1 · {best:.4f}")
        for axis in (loss, metric):
            axis.axvline(best_epoch, color="0.5", linestyle="--", linewidth=1)
            axis.set_xlabel("Эпоха", fontsize=8)
            axis.grid(alpha=0.25)
    save_plot(fig, output)


def write_gallery(
    output: Path, data_root: Path, cases: pd.DataFrame, model_names: dict, title: str
) -> None:
    errors = cases[[f"{name}_error" for name in model_names]].sum(axis=1)
    shown = cases.loc[
        errors[errors > 0].sort_values(ascending=False, kind="stable").index
    ]
    for start in range(0, len(shown), 18):
        page = shown.iloc[start : start + 18]
        rows = (len(page) + 2) // 3
        fig, axes = plt.subplots(
            rows, 3, figsize=(10, 2.8 * rows), squeeze=False, layout="constrained"
        )
        fig.suptitle(f"{title} · {start + 1}–{start + len(page)} из {len(shown)}")
        for axis in axes.flat:
            axis.axis("off")
        for axis, (source, row) in zip(axes.flat, page.iterrows()):
            show_image(axis, data_root, row["path"])
            wrong = [
                f"{short} → {SHORT_LABEL[row[f'{name}_prediction']]}"
                for name, short in model_names.items()
                if row[f"{name}_error"]
            ]
            axis.set_title(SHORT_LABEL[row["label"]] + " · " + source[:30], fontsize=8)
            axis.text(
                0.5,
                0.02,
                "\n".join(wrong),
                transform=axis.transAxes,
                ha="center",
                va="bottom",
                fontsize=7,
                bbox={"facecolor": "white", "alpha": 0.92, "pad": 2},
            )
        save_plot(fig, output / f"gallery_{start // 18 + 1:02d}.png")


def write_evaluation(
    output: Path,
    data_root: Path,
    rows: pd.DataFrame,
    predictions: pd.DataFrame,
    gallery_models: dict,
    title: str,
    repeats: int,
    seed: int,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    observed, samples = bootstrap_scores(
        rows["label"].to_numpy(), predictions, repeats, seed
    )
    cases = rows[["path", "label"]].copy()
    errors = predictions.ne(rows["label"], axis=0)
    intervals, recall, delta = [], [], []
    for model in predictions:
        low, high = np.quantile(samples[model], [0.025, 0.975])
        intervals.append(
            {
                "model": model,
                "source_count": len(rows),
                "errors": int(errors[model].sum()),
                "macro_f1": observed[model],
                "ci_low": low,
                "ci_high": high,
            }
        )
        cases[f"{model}_prediction"] = predictions[model]
        cases[f"{model}_error"] = errors[model]
        for label, group in errors[model].groupby(rows["label"]):
            correct = int((~group).sum())
            recall.append(
                {
                    "model": model,
                    "label": label,
                    "correct": correct,
                    "source_count": len(group),
                    "recall": correct / len(group),
                }
            )
    for model, reference in combinations(predictions.columns, 2):
        low, high = np.quantile(samples[model] - samples[reference], [0.025, 0.975])
        model_errors, reference_errors = errors[model], errors[reference]
        same_error = model_errors & reference_errors
        delta.append(
            {
                "model": model,
                "reference": reference,
                "source_count": len(rows),
                "delta_macro_f1": observed[model] - observed[reference],
                "ci_low": low,
                "ci_high": high,
                "both_wrong": int(same_error.sum()),
                "same_wrong_class": int(
                    (same_error & predictions[model].eq(predictions[reference])).sum()
                ),
                "model_only_wrong": int((model_errors & ~reference_errors).sum()),
                "reference_only_wrong": int((reference_errors & ~model_errors).sum()),
            }
        )
    cases["gallery_model_errors"] = errors[list(gallery_models)].sum(axis=1)
    cases["all_model_errors"] = errors.sum(axis=1)
    cases.to_csv(output / "predictions_by_source.csv")
    pd.DataFrame(intervals).to_csv(output / "macro_f1.csv", index=False)
    pd.DataFrame(recall).to_csv(output / "recall_by_class.csv", index=False)
    pd.DataFrame(delta).to_csv(output / "paired_comparisons.csv", index=False)
    write_gallery(output, data_root, cases, gallery_models, title)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--export", type=Path, default=DEFAULT_EXPORT)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/analysis_2026-12-09")
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-repeats", type=int, default=10_000)
    args = parser.parse_args()
    if args.seed < 0 or args.bootstrap_repeats < 2:
        parser.error("Требуются неотрицательный seed и хотя бы два bootstrap-повтора")

    split_path = args.export / "data/splits/split.csv"
    manifest_path = split_path.with_name("images.csv")
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    partitions = load_split(split_path)
    expected, predictions, inputs, histories = collect_predictions(
        args.export, partitions, split_hash
    )
    write_eda(
        args.data_root, manifest_path, partitions, args.output_dir / "eda", args.seed
    )
    for partition, pred in predictions.items():
        first = [model for model in pred if not model.startswith("posttest_")]
        for stage, models, gallery in (
            ("first_stage", first, FIRST_GALLERY),
            ("posttest", list(POSTTEST_GALLERY), POSTTEST_GALLERY),
        ):
            write_evaluation(
                args.output_dir / stage / partition,
                args.data_root,
                expected[partition],
                pred[models],
                gallery,
                f"{stage} · {partition}",
                args.bootstrap_repeats,
                args.seed,
            )
    write_curves(
        args.output_dir / "first_stage" / "training_curves.png",
        histories,
        {"architecture_baseline/cnn_scratch": "CNN scratch", **FIRST_GALLERY},
        "Первый этап · выбранные checkpoints",
    )
    write_curves(
        args.output_dir / "posttest" / "training_curves.png",
        histories,
        {
            model: name
            for model, name in POSTTEST_GALLERY.items()
            if model.startswith("posttest_")
        },
        "Дополнительные прогоны регуляризации",
    )
    summary = {
        "seed": args.seed,
        "bootstrap_repeats": args.bootstrap_repeats,
        "bootstrap_unit": "source_id, stratified by observed true label",
        "interval_percentiles": [2.5, 97.5],
        "split_sha256": split_hash,
        "images_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "prediction_files": inputs,
        "training_histories": {
            model: {
                "path": str(path.relative_to(args.export)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "best_epoch": epoch,
            }
            for model, (path, epoch) in histories.items()
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Анализ завершён: {args.output_dir}")


if __name__ == "__main__":
    main()
