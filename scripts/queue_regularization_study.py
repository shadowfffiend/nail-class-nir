"""Четыре заранее заданных опыта регуляризации после первой оценки test.

Для EfficientNet-B0 и Swin-T меняется по одному параметру за запуск:
weight decay или label smoothing. Затем те же четыре checkpoints повторно
оцениваются на test как дополнительный исследовательский этап.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "regularization_study"
EXPECTED_SPLIT_SHA256 = "d395f9f5a857b5a406e841eb9126834e1d4ab1158552e5c0e7ff594d07326a79"
PLAN = (
    ("efficientnet_b0", "0.0003", "0.01", "0.0", "posttest_efficientnet_b0_wd_1e_2"),
    ("efficientnet_b0", "0.0003", "0.0001", "0.05", "posttest_efficientnet_b0_ls_005"),
    ("swin_t", "0.0001", "0.01", "0.0", "posttest_swin_t_wd_1e_2"),
    ("swin_t", "0.0001", "0.0001", "0.05", "posttest_swin_t_ls_005"),
)


def now() -> str:
    return datetime.now(UTC).isoformat()


def write_status(status: dict) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT / "queue-status.json.tmp"
    temporary.write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(OUTPUT / "queue-status.json")


def run_logged(command: list[str], log_path: Path, environment: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("Command: " + " ".join(command) + "\n")
        log.flush()
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
        log.write(f"\nExit code: {result.returncode}\n")
    if result.returncode != 0:
        raise RuntimeError(f"Команда завершилась с кодом {result.returncode}; см. {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_revision):
        parser.error("--source-revision должен быть полным hash Git-коммита")

    runs = [
        {
            "model": model,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "label_smoothing": label_smoothing,
            "augmentation_enabled": True,
            "seed": 42,
            "trial": trial,
            "output_dir": str(OUTPUT / trial),
            "state": "pending",
        }
        for model, learning_rate, weight_decay, label_smoothing, trial in PLAN
    ]
    if args.dry_run:
        print(json.dumps(runs, ensure_ascii=False, indent=2))
        return
    if (OUTPUT / "queue-status.json").exists() or any(
        Path(run["output_dir"]).exists() for run in runs
    ):
        raise FileExistsError(
            f"Результаты {OUTPUT} уже существуют; повторный запуск может их перезаписать"
        )

    environment = os.environ.copy()
    environment["NAIL_REQUIRE_CUDA"] = "1"
    status = {
        "phase": "post_test_exploratory",
        "source_revision": args.source_revision,
        "split_sha256": EXPECTED_SPLIT_SHA256,
        "state": "running",
        "started_at": now(),
        "preflight": "pending",
        "runs": runs,
    }
    write_status(status)
    try:
        run_logged(
            [sys.executable, "-u", "-m", "nail_nir.preflight", "--require-cuda"],
            OUTPUT / "preflight.log",
            environment,
        )
        split_hash = hashlib.sha256((ROOT / "data/splits/split.csv").read_bytes()).hexdigest()
        if split_hash != EXPECTED_SPLIT_SHA256:
            raise ValueError(f"Split изменился: {split_hash}")
        status["preflight"] = "complete"
        write_status(status)

        for run in runs:
            run["state"] = "training"
            run["started_at"] = now()
            write_status(status)
            output_dir = Path(run["output_dir"])
            run_logged(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "nail_nir.train",
                    f"model={run['model']}",
                    f"model.learning_rate={run['learning_rate']}",
                    f"train.weight_decay={run['weight_decay']}",
                    f"train.label_smoothing={run['label_smoothing']}",
                    f"train.seed={run['seed']}",
                    f"trial={run['trial']}",
                    f"source_revision={args.source_revision}",
                    "preprocessing.augmentation.enabled=true",
                    f"hydra.run.dir=artifacts/regularization_study/{run['trial']}",
                ],
                output_dir / "train.log",
                environment,
            )
            summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
            if summary["smoke"] or summary["split_sha256"] != EXPECTED_SPLIT_SHA256:
                raise ValueError(f"Некорректная сводка обучения: {output_dir}")
            run["best_epoch"] = summary["best_epoch"]
            run["validation_macro_f1"] = summary["best_validation_metrics"]["macro_f1"]
            run["state"] = "trained"
            run["trained_at"] = now()
            write_status(status)

        for run in runs:
            run["state"] = "testing"
            write_status(status)
            output_dir = Path(run["output_dir"])
            run_logged(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "nail_nir.evaluate",
                    "--checkpoint",
                    str(output_dir / "best.pt"),
                    "--partition",
                    "test",
                ],
                output_dir / "test.log",
                environment,
            )
            metrics = json.loads(
                (output_dir / "evaluation_test/metrics.json").read_text(encoding="utf-8")
            )
            run["test_macro_f1"] = metrics["macro_f1"]
            run["test_accuracy"] = metrics["accuracy"]
            run["state"] = "complete"
            run["finished_at"] = now()
            write_status(status)

        status["state"] = "complete"
    except Exception as error:
        status["state"] = "failed"
        status["error"] = str(error)
        raise
    finally:
        status["finished_at"] = now()
        write_status(status)


if __name__ == "__main__":
    main()
