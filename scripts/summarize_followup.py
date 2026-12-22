"""Проверить выгрузку трёх новых обучений и сравнить их на Windows validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import zipfile
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from queue_followup_study import EXPECTED_SPLIT_SHA256, OUTPUT, PLAN, ROOT

from nail_nir.analysis import aligned_predictions, bootstrap_scores, plt, save_plot
from nail_nir.baseline import measure
from nail_nir.data import LABELS, load_split
from nail_nir.models import build_model
from nail_nir.provenance import code_sha256

HISTORICAL = {
    "cnn_scratch": "architecture_baseline/cnn_scratch/seed_42/20261202_182740",
    "efficientnet_b0": "efficientnet_b0_lr_3e_4/efficientnet_b0/seed_42/20261202_190147",
}
CONTRASTS = {
    "cnn_scratch_epochs60": ("CNN scratch · лимит 60 эпох", "train", "epochs"),
    "efficientnet_b0_image320": (
        "EfficientNet-B0 · 320×320",
        "preprocessing",
        "image_size",
    ),
    "efficientnet_b0_sources": (
        "EfficientNet-B0 · выборка по источникам",
        "train",
        "sampling",
    ),
}
HISTORY_COLUMNS = (
    "train_loss",
    "validation_loss",
    "validation_macro_f1",
    "validation_accuracy",
    "learning_rate",
)
BOOTSTRAP_REPEATS = 10_000
SEED = 42


@dataclass
class Run:
    directory: Path
    summary: dict
    config: dict
    history: pd.DataFrame
    predictions: pd.Series
    metrics: dict
    hashes: dict[str, str]

    def record(self) -> dict:
        return {
            "trial": self.summary["trial"],
            "directory": str(self.directory),
            "model": self.config["model"]["name"],
            "initial_learning_rate": self.config["model"]["learning_rate"],
            "batch_size": self.config["model"]["batch_size"],
            "image_size": self.config["preprocessing"]["image_size"],
            "sampling": self.config["train"]["sampling"],
            "epoch_limit": self.config["train"]["epochs"],
            "epochs_run": len(self.history),
            "best_epoch": self.summary["best_epoch"],
            "duration_seconds": self.summary["duration_seconds"],
            "seconds_per_completed_epoch": self.summary["duration_seconds"]
            / len(self.history),
            "parameter_count": self.summary["parameter_count"],
            "source_revision": self.summary["source_revision"],
            "source_code_sha256": self.summary.get("source_code_sha256"),
            "metrics": self.metrics,
            "sha256": self.hashes,
        }


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_metrics(saved: dict, actual: dict, path: Path) -> None:
    for key in ("sample_count", "labels", "confusion_matrix"):
        if saved.get(key) != actual[key]:
            raise ValueError(f"{path}: метрика {key} расходится с validation CSV")
    pairs = {
        key: (saved.get(key), actual[key])
        for key in ("accuracy", "macro_f1", "macro_recall")
    }
    recalls = saved.get("per_class_recall", {})
    if recalls.keys() != actual["per_class_recall"].keys():
        raise ValueError(
            f"{path}: состав классов для recall расходится с validation CSV"
        )
    pairs.update(
        {
            f"recall[{label}]": (recalls[label], score)
            for label, score in actual["per_class_recall"].items()
        }
    )
    for key, (reported, calculated) in pairs.items():
        if reported is None or not math.isclose(
            reported, calculated, abs_tol=1e-12, rel_tol=0
        ):
            raise ValueError(f"{path}: метрика {key} расходится с validation CSV")


def load_run(
    directory: Path,
    expected_rows: pd.DataFrame,
    input_hashes: dict[str, str],
    expected_train: tuple[int, int],
    *,
    identity: dict | None = None,
    expected_checkpoint_sha256: str | None = None,
) -> Run:
    summary = read_json(directory / "summary.json")
    hydra_path = directory / ".hydra/config.yaml"
    hydra_config = (
        OmegaConf.to_container(OmegaConf.load(hydra_path), resolve=True)
        if hydra_path.is_file()
        else None
    )
    if identity is None:
        if hydra_config is None:
            raise FileNotFoundError(hydra_path)
        config = hydra_config
        config["train"].setdefault("sampling", "images")
        config["train"].setdefault("label_smoothing", 0.0)
    else:
        config = summary["config"]
        if hydra_config is not None and hydra_config != config:
            raise ValueError(f"{directory}: Hydra config расходится со сводкой")
        for key in ("source_revision_kind", "source_code_sha256", "source_revision"):
            if summary.get(key) != identity[key] or (
                key != "source_code_sha256" and config.get(key) != identity[key]
            ):
                raise ValueError(
                    f"{directory}: происхождение исходников расходится по {key}"
                )
        counts = (summary["train_images"], summary["train_sources"])
        if (
            counts != expected_train
            or summary["train_samples_per_epoch"] != expected_train[0]
            or summary["sampling"] != config["train"]["sampling"]
        ):
            raise ValueError(
                f"{directory}: train sampling расходится со сводкой или split"
            )

    history = pd.DataFrame(read_json(directory / "history.json"))
    if history.empty or history["epoch"].tolist() != list(range(1, len(history) + 1)):
        raise ValueError(f"{directory}: нарушена последовательность эпох")
    if not np.isfinite(history[list(HISTORY_COLUMNS)].to_numpy()).all():
        raise ValueError(f"{directory}: история содержит неконечные значения")
    best = history.loc[history["validation_macro_f1"].idxmax()]
    if (
        len(history) > config["train"]["epochs"]
        or (
            len(history) < config["train"]["epochs"]
            and len(history) - best["epoch"] != config["train"]["patience"]
        )
        or summary["best_epoch"] != best["epoch"]
        or not math.isfinite(summary["duration_seconds"])
        or summary["duration_seconds"] <= 0
    ):
        raise ValueError(
            f"{directory}: эпохи или продолжительность расходятся с планом и сводкой"
        )

    if (
        summary["smoke"]
        or summary["device"] != "cuda"
        or summary["seed"] != config["train"]["seed"]
        or summary["trial"] != config["trial"]
        or summary["source_revision"] != config["source_revision"]
        or summary["model"] != config["model"]["name"]
        or summary["validation_sources"] != len(expected_rows)
        or summary["train_images"] != expected_train[0]
        or any(summary.get(key) != value for key, value in input_hashes.items())
    ):
        raise ValueError(
            f"{directory}: параметры или контрольные суммы сводки расходятся с входами"
        )

    csv_path = directory / "validation_predictions.csv"
    predictions = aligned_predictions(csv_path, expected_rows)
    metrics = measure(expected_rows["label"].tolist(), predictions.to_numpy())
    validate_metrics(summary["best_validation_metrics"], metrics, csv_path)
    for metric in ("macro_f1", "accuracy"):
        if not math.isclose(
            best[f"validation_{metric}"], metrics[metric], abs_tol=1e-12, rel_tol=0
        ):
            raise ValueError(
                f"{directory}: validation {metric} лучшей эпохи расходится с CSV"
            )

    checkpoint_path = directory / "best.pt"
    checkpoint_hash = sha256(checkpoint_path)
    if (
        expected_checkpoint_sha256 is not None
        and checkpoint_hash != expected_checkpoint_sha256
    ):
        raise ValueError(f"{checkpoint_path}: SHA-256 отличается от Windows")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = {
        "model_name": config["model"]["name"],
        "pretrained": config["model"]["pretrained"],
        "labels": list(LABELS),
        "image_size": config["preprocessing"]["image_size"],
        "preprocessing": config["preprocessing"],
        "epoch": summary["best_epoch"],
        "split_sha256": input_hashes["split_sha256"],
        "source_revision": summary["source_revision"],
    }
    if identity is not None:
        metadata.update(
            config=config,
            source_code_sha256=identity["source_code_sha256"],
            source_revision_kind=identity["source_revision_kind"],
            label_smoothing=config["train"]["label_smoothing"],
            sampling=config["train"]["sampling"],
            train_sources=expected_train[1],
        )
    for key, value in metadata.items():
        if checkpoint.get(key) != value:
            raise ValueError(
                f"{checkpoint_path}: {key} расходится со сводкой или конфигурацией"
            )
    model = build_model(config["model"]["name"], len(LABELS), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    if (
        sum(parameter.numel() for parameter in model.parameters())
        != summary["parameter_count"]
    ):
        raise ValueError(f"{checkpoint_path}: число параметров расходится со сводкой")

    hashes = {
        "best.pt": checkpoint_hash,
        "summary.json": sha256(directory / "summary.json"),
        "history.json": sha256(directory / "history.json"),
        csv_path.name: sha256(csv_path),
    }
    if hydra_path.is_file():
        hashes[".hydra/config.yaml"] = sha256(hydra_path)
    return Run(directory, summary, config, history, predictions, metrics, hashes)


def verify_treatment(control: Run, followup: Run, parameters: dict) -> None:
    trial = parameters["trial"]
    _, section, key = CONTRASTS[trial]
    fields = ("data", "model", "preprocessing", "train")
    expected = deepcopy({field: control.config[field] for field in fields})
    expected[section][key] = parameters[key]
    if expected != {field: followup.config[field] for field in fields}:
        raise ValueError(
            f"{trial}: изменилась конфигурация за пределами {section}.{key}"
        )


def compare(control: Run, followup: Run, expected_rows: pd.DataFrame) -> dict:
    predictions = pd.DataFrame(
        {"control": control.predictions, "followup": followup.predictions}
    )
    truth = expected_rows["label"]
    observed, bootstrap = bootstrap_scores(
        truth.to_numpy(), predictions, BOOTSTRAP_REPEATS, SEED
    )
    distribution = bootstrap["followup"] - bootstrap["control"]
    lower, upper = np.quantile(distribution, [0.025, 0.975])
    was_correct = control.predictions.eq(truth)
    is_correct = followup.predictions.eq(truth)
    return {
        "control": control.record(),
        "followup": followup.record(),
        "delta_macro_f1": observed["followup"] - observed["control"],
        "delta_macro_f1_ci95": [float(lower), float(upper)],
        "delta_accuracy": followup.metrics["accuracy"] - control.metrics["accuracy"],
        "corrected": int((~was_correct & is_correct).sum()),
        "regressions": int((was_correct & ~is_correct).sum()),
    }


def cnn_prefix(control: Run, followup: Run) -> dict:
    length = min(30, len(control.history), len(followup.history))
    differences = {}
    for key in HISTORY_COLUMNS:
        historical = control.history[key]
        if key == "learning_rate":
            historical = historical.shift(
                fill_value=control.config["model"]["learning_rate"]
            )
        left = historical.iloc[:length].to_numpy()
        right = followup.history[key].iloc[:length].to_numpy()
        equal = np.isclose(left, right, atol=1e-12, rtol=0)
        mismatches = np.flatnonzero(~equal)
        differences[key] = {
            "matching_epochs": int(equal.sum()),
            "first_different_epoch": int(mismatches[0] + 1)
            if mismatches.size
            else None,
            "max_absolute_difference": float(np.max(np.abs(left - right))),
        }
    return {
        "compared_epochs": length,
        "absolute_tolerance": 1e-12,
        "metrics": differences,
    }


def write_plot(control: Run, followup: Run, title: str, path: Path) -> None:
    figure, (f1, loss) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    figure.suptitle(title)
    for run, label, color in (
        (control, "Контроль", "#24627b"),
        (followup, "Новый запуск", "#b65127"),
    ):
        history = run.history
        f1.plot(
            history["epoch"], history["validation_macro_f1"], color=color, label=label
        )
        f1.scatter(
            run.summary["best_epoch"], run.metrics["macro_f1"], color=color, zorder=3
        )
        loss.plot(
            history["epoch"],
            history["train_loss"],
            linestyle="--",
            color=color,
            label=f"{label}, train",
        )
        loss.plot(
            history["epoch"],
            history["validation_loss"],
            color=color,
            label=f"{label}, validation",
        )
    f1.set_ylabel("Validation macro-F1")
    loss.set_ylabel("Cross-entropy loss")
    for axis in (f1, loss):
        axis.set_xlabel("Эпоха")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    save_plot(figure, path)


def verify_snapshot(followup: Path, status: dict) -> dict[str, str]:
    digest = status["source_code_sha256"]
    name = f"source-{digest}.zip"
    if (
        status["phase"] != "post_test_validation_only"
        or status["source_revision_kind"] != "snapshot_base"
        or status["source_archive"] != name
    ):
        raise ValueError("Не совпадают этап исследования или имя снимка исходников")
    archive_path = followup / name
    with zipfile.ZipFile(archive_path) as archive:
        snapshot = {name: archive.read(name) for name in archive.namelist()}
    if code_sha256(snapshot) != digest:
        raise ValueError(
            f"{archive_path}: SHA-256 исходников отличается от статуса очереди"
        )
    return {"code_sha256": digest, "archive_sha256": sha256(archive_path), "file": name}


def load_followup(
    followup: Path,
    status: dict,
    expected_rows: pd.DataFrame,
    input_hashes: dict[str, str],
    expected_train: tuple[int, int],
) -> dict[str, Run]:
    if [run["parameters"] for run in status["runs"]] != list(PLAN):
        raise ValueError("Очередь расходится с зафиксированным планом")
    manifest = followup / "checkpoint-sha256.json"
    hashes = read_json(manifest) if manifest.is_file() else {}
    runs = {}
    checkpoint_paths = set()
    for entry in status["runs"]:
        parameters = entry["parameters"]
        trial = parameters["trial"]
        relative = Path(entry["output_dir"])
        if (
            entry["state"] != "complete"
            or relative.parent != Path("neural") / trial
            or not any(
                attempt["state"] == "complete"
                and attempt["output_dir"] == entry["output_dir"]
                for attempt in entry["attempts"]
            )
        ):
            raise ValueError(f"{trial}: не подтверждён путь завершённого опыта")
        checkpoint_path = (relative / "best.pt").as_posix()
        checkpoint_paths.add(checkpoint_path)
        if manifest.is_file() and checkpoint_path not in hashes:
            raise ValueError(f"{manifest}: отсутствует SHA-256 для {checkpoint_path}")
        run = load_run(
            followup / relative,
            expected_rows,
            input_hashes,
            expected_train,
            identity=status,
            expected_checkpoint_sha256=hashes.get(checkpoint_path),
        )
        if (
            run.summary["trial"] != trial
            or run.summary["best_epoch"] != entry["best_epoch"]
            or not math.isclose(
                run.metrics["macro_f1"],
                entry["validation_macro_f1"],
                abs_tol=1e-12,
                rel_tol=0,
            )
            or not math.isclose(
                run.metrics["accuracy"],
                entry["validation_accuracy"],
                abs_tol=1e-12,
                rel_tol=0,
            )
        ):
            raise ValueError(
                f"{trial}: лучший результат расходится со статусом очереди"
            )
        runs[trial] = run
    if manifest.is_file() and checkpoint_paths != hashes.keys():
        raise ValueError(f"{manifest}: состав checkpoints отличается от очереди")
    return runs


def write_report(
    path: Path, output: Path, result: dict, followup: Path, export: Path
) -> None:
    def link(target: Path) -> str:
        return Path(os.path.relpath(target, path.parent)).as_posix()

    lines = [
        "# Результаты уточняющих нейросетевых опытов",
        "",
        (
            f"Три запуска сопоставлены с историческими контролями на {result['validation_sources']} исходном снимке validation. "
            "Для каждого запуска выбран checkpoint первой эпохи с максимальным validation macro-F1. "
            "Пути, метки и метрики сверены с сохранёнными предсказаниями. Оценка использует один seed. "
            "Этап проведён после просмотра первого test, а текущие измерения относятся к validation."
        ),
        "",
        "## Качество на validation",
        "",
        "| Опыт | Контроль macro-F1 | Новый macro-F1 | Δ macro-F1 | 95% интервал Δ | Accuracy контроль → опыт | Исправлено / новых ошибок |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for trial, pair in result["comparisons"].items():
        old, new = pair["control"]["metrics"], pair["followup"]["metrics"]
        low, high = pair["delta_macro_f1_ci95"]
        title = CONTRASTS[trial][0]
        lines.append(
            f"| {title} | {old['macro_f1']:.4f} | {new['macro_f1']:.4f} "
            f"| {pair['delta_macro_f1']:+.4f} | [{low:+.4f}; {high:+.4f}] "
            f"| {old['accuracy']:.4f} → {new['accuracy']:.4f} "
            f"| {pair['corrected']} / {pair['regressions']} |"
        )
    lines.extend(
        [
            "",
            (
                f"Парный процентильный bootstrap использует {BOOTSTRAP_REPEATS:,} выборок с возвращением по исходным снимкам, "
                f"сохраняет число снимков каждого класса и использует общие индексы для обоих вариантов в паре (seed {SEED}). "
                "Интервалы условны на уже выбранных checkpoints. Они не учитывают повторный выбор эпохи, "
                "поиск исторических гиперпараметров и разброс между seed. Переиспользование validation ограничивает выводы о новых данных."
            ),
            "",
            "## Обучение и вычислительный бюджет",
            "",
            "| Опыт | Эпох выполнено / лимит, контроль → опыт | Лучшая эпоха | Время, с | Время на эпоху, с | Параметры, контроль → опыт | Кривые |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for trial, pair in result["comparisons"].items():
        old, new = pair["control"], pair["followup"]
        title = CONTRASTS[trial][0]
        lines.append(
            f"| {title} | {old['epochs_run']}/{old['epoch_limit']} → {new['epochs_run']}/{new['epoch_limit']} "
            f"| {old['best_epoch']} → {new['best_epoch']} | {old['duration_seconds']:.1f} → {new['duration_seconds']:.1f} "
            f"| {old['seconds_per_completed_epoch']:.2f} → {new['seconds_per_completed_epoch']:.2f} "
            f"| {old['parameter_count']} → {new['parameter_count']} | [F1 и loss]({link(output / f'{trial}.png')}) |"
        )
    prefix = result["cnn_first_30"]
    lines.extend(
        [
            "",
            (
                "Продолжительность взята из сводок отдельных запусков. Время на эпоху включает train, validation и запись артефактов. "
                "Контроли обучались раньше, поэтому различия окружения, фоновой нагрузки, диска и журналирования влияют на это сравнение. "
                "Для 320×320 число параметров остаётся прежним при большем объёме обработки каждого изображения. "
                "Выборка по исходным снимкам меняет веса вариантов и вводит возвращение. Эффект относится к обоим изменениям. "
                "Число извлечений за эпоху одинаково."
            ),
            "",
            "## Первые эпохи CNN scratch",
            "",
            (
                f"Сопоставлены первые {prefix['compared_epochs']} общих эпох на одинаковом split. "
                "Старый журнал записывал learning rate после вызова scheduler, то есть значение для следующей эпохи. "
                "Новый журнал записывает значение, использованное в текущей эпохе. "
                "Для сопоставления использована начальная ставка для первой эпохи и ставка из предыдущей строки старого журнала для последующих."
            ),
            "",
            "| Показатель | Совпало эпох | Первая различающаяся эпоха | Максимальное отклонение |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for key, values in prefix["metrics"].items():
        first = values["first_different_epoch"] or "—"
        lines.append(
            f"| `{key}` | {values['matching_epochs']}/{prefix['compared_epochs']} "
            f"| {first} | {values['max_absolute_difference']:.3g} |"
        )
    manifest_note = (
        "SHA-256 новых checkpoint совпали с контрольными суммами Windows."
        if result["windows_checkpoint_hashes_verified"]
        else "SHA-256 checkpoint вычислены из локальной копии. Контрольные суммы Windows для сравнения отсутствовали."
    )
    lines.extend(
        [
            "",
            f"Совпадение в таблице определяется абсолютным допуском {prefix['absolute_tolerance']:.0e}.",
            "",
            "## Проверка и воспроизведение",
            "",
            (
                f"Для каждого checkpoint проверены лучшая эпоха, конфигурация и загрузка весов. {manifest_note} "
                f"SHA-256 исходников в архиве совпал со статусом очереди, сводками и checkpoint. "
                f"[Снимок исходников]({link(followup / result['source']['file'])})."
            ),
            "",
            (
                f"Windows split SHA-256 `{result['split_sha256']}`. "
                f"Базовый Git-коммит `{result['source_revision']}`. "
                f"SHA-256 фактического кода `{result['source']['code_sha256']}`. "
                f"[Статус очереди]({link(followup / 'queue-status.json')}) и [полная сверка]({link(output / 'comparison.json')})."
            ),
            "",
            "Команда запуска из корня проекта после выгрузки артефактов.",
            "",
            "```bash",
            f".venv/bin/python scripts/summarize_followup.py --followup {link_from_root(followup)} --export {link_from_root(export)}",
            "```",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def link_from_root(path: Path) -> str:
    import shlex

    return shlex.quote(os.path.relpath(path, ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup", type=Path, default=OUTPUT)
    parser.add_argument(
        "--export", type=Path, default=ROOT / "artifacts/windows_export_2026-12-03"
    )
    parser.add_argument(
        "--report", type=Path, default=ROOT / "reports/followup_training_results.md"
    )
    parser.add_argument(
        "--history-only",
        action="store_true",
        help="Проверить только исходные Windows контроли",
    )
    args = parser.parse_args()
    status = None
    if not args.history_only:
        status = read_json(args.followup / "queue-status.json")
        if status["state"] != "complete" or status["preflight"] != "complete":
            parser.error(f"Очередь еще не завершена ({status['state']})")

    split = args.export / "data/splits/split.csv"
    split_hash = sha256(split)
    if split_hash != EXPECTED_SPLIT_SHA256 or (
        status is not None and status["split_sha256"] != split_hash
    ):
        raise ValueError("Windows split отличается от заранее зафиксированного")
    partitions = load_split(split)
    expected_rows = (
        pd.DataFrame(partitions["validation"])
        .set_index("source_id", verify_integrity=True)
        .sort_index()
    )
    if len(expected_rows) != 201:
        raise ValueError("Ожидался 201 исходный снимок validation")
    expected_train = (
        len(partitions["train"]),
        len({row["source_id"] for row in partitions["train"]}),
    )
    input_hashes = {
        "split_sha256": split_hash,
        "images_manifest_sha256": sha256(split.with_name("images.csv")),
    }

    controls = {
        model: load_run(
            args.export / "artifacts/neural" / relative,
            expected_rows,
            input_hashes,
            expected_train,
        )
        for model, relative in HISTORICAL.items()
    }
    if status is None:
        print(
            json.dumps(
                {key: run.record() for key, run in controls.items()},
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    source = verify_snapshot(args.followup, status)
    runs = load_followup(
        args.followup, status, expected_rows, input_hashes, expected_train
    )
    result = {
        "validation_sources": len(expected_rows),
        "split_sha256": split_hash,
        "images_manifest_sha256": input_hashes["images_manifest_sha256"],
        "source_revision": status["source_revision"],
        "source": source,
        "queue_status_sha256": sha256(args.followup / "queue-status.json"),
        "windows_checkpoint_hashes_verified": (
            args.followup / "checkpoint-sha256.json"
        ).is_file(),
        "bootstrap": {
            "seed": SEED,
            "repeats": BOOTSTRAP_REPEATS,
            "conditioned_on_selected_checkpoints": True,
            "class_stratified_paired_sources": True,
        },
        "comparisons": {},
        "cnn_first_30": cnn_prefix(
            controls["cnn_scratch"], runs["cnn_scratch_epochs60"]
        ),
    }
    for parameters in PLAN:
        trial = parameters["trial"]
        control, run = controls[parameters["model"]], runs[trial]
        verify_treatment(control, run, parameters)
        result["comparisons"][trial] = compare(control, run, expected_rows)

    output = args.followup / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    for parameters in PLAN:
        trial = parameters["trial"]
        write_plot(
            controls[parameters["model"]],
            runs[trial],
            CONTRASTS[trial][0],
            output / f"{trial}.png",
        )
    comparison_path = output / "comparison.json"
    comparison_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_report(args.report, output, result, args.followup, args.export)
    print(f"Сверка: {comparison_path}\nОтчёт: {args.report}")


if __name__ == "__main__":
    main()
