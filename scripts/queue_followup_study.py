"""Последовательно выполнить три фиксированных нейросетевых опыта на CUDA."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from nail_nir.provenance import code_sha256, read_code_snapshot

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "followup_2026-12-09"
EXPECTED_SPLIT_SHA256 = (
    "d395f9f5a857b5a406e841eb9126834e1d4ab1158552e5c0e7ff594d07326a79"
)
PLAN = (
    {
        "trial": "cnn_scratch_epochs60",
        "model": "cnn_scratch",
        "learning_rate": 0.001,
        "epochs": 60,
        "image_size": 224,
        "sampling": "images",
    },
    {
        "trial": "efficientnet_b0_image320",
        "model": "efficientnet_b0",
        "learning_rate": 0.0003,
        "epochs": 30,
        "image_size": 320,
        "sampling": "images",
    },
    {
        "trial": "efficientnet_b0_sources",
        "model": "efficientnet_b0",
        "learning_rate": 0.0003,
        "epochs": 30,
        "image_size": 224,
        "sampling": "sources",
    },
)


def now() -> str:
    return datetime.now(UTC).isoformat()


@contextmanager
def queue_lock():
    """Исключить параллельный запуск; ОС освобождает блокировку при выходе."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "queue.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Очередь уже запущена") from error
        else:
            import fcntl

            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Очередь уже запущена") from error
        yield


def write_status(status: dict) -> None:
    temporary = OUTPUT / "queue-status.json.tmp"
    temporary.write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(OUTPUT / "queue-status.json")


def save_snapshot(snapshot: dict[str, bytes], digest: str) -> str:
    archive_path = OUTPUT / f"source-{digest}.zip"
    if archive_path.exists():
        with zipfile.ZipFile(archive_path) as archive:
            saved = {name: archive.read(name) for name in archive.namelist()}
        if saved != snapshot:
            raise ValueError(
                f"Снимок исходников отличается от текущего кода: {archive_path}"
            )
    else:
        temporary = archive_path.with_suffix(".zip.tmp")
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for path, contents in sorted(snapshot.items()):
                archive.writestr(path, contents)
        temporary.replace(archive_path)
    return archive_path.name


def run_logged(command: list[str], log_path: Path, environment: dict[str, str]) -> None:
    with log_path.open("x", encoding="utf-8") as log:
        log.write(json.dumps(command, ensure_ascii=False) + "\n")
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
    if result.returncode:
        raise RuntimeError(
            f"Команда завершилась с кодом {result.returncode}; см. {log_path}"
        )


def attempt_dir(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        attempt = parent / f"attempt_{number:03d}"
        try:
            attempt.mkdir()
            return attempt
        except FileExistsError:
            number += 1


def build_train_command(run: dict, directory: Path, revision: str) -> list[str]:
    return [
        sys.executable,
        "-u",
        "-m",
        "nail_nir.train",
        f"model={run['model']}",
        f"model.learning_rate={run['learning_rate']}",
        "model.batch_size=16",
        f"train.epochs={run['epochs']}",
        f"train.sampling={run['sampling']}",
        "train.seed=42",
        "train.patience=5",
        "train.weight_decay=0.0001",
        "train.label_smoothing=0.0",
        f"preprocessing.image_size={run['image_size']}",
        "preprocessing.augmentation.enabled=true",
        "experiment=nail-nir-followup-2026-12-09",
        f"trial={run['trial']}",
        f"source_revision={revision}",
        "source_revision_kind=snapshot_base",
        f"hydra.run.dir={directory.relative_to(ROOT).as_posix()}",
    ]


def validated_summary(directory: Path, run: dict, identity: dict) -> dict:
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    cfg = summary["config"]
    expected = {
        "trial": run["trial"],
        "model": run["model"],
        "seed": 42,
        "sampling": run["sampling"],
        "source_revision": identity["source_revision"],
        "source_revision_kind": "snapshot_base",
        "source_code_sha256": identity["source_code_sha256"],
        "split_sha256": EXPECTED_SPLIT_SHA256,
        "device": "cuda",
        "smoke": False,
    }
    if (
        any(summary.get(key) != value for key, value in expected.items())
        or cfg["train"]["epochs"] != run["epochs"]
        or cfg["preprocessing"]["image_size"] != run["image_size"]
        or cfg["model"]["learning_rate"] != run["learning_rate"]
        or cfg["model"]["batch_size"] != 16
        or summary["train_images"] != summary["train_samples_per_epoch"]
        or not 1 <= summary["best_epoch"] <= run["epochs"]
        or not 0 <= summary["best_validation_metrics"]["macro_f1"] <= 1
        or not all(
            (directory / filename).is_file()
            for filename in (
                "best.pt",
                "history.json",
                "validation_predictions.csv",
                "train.log",
            )
        )
    ):
        raise ValueError(f"Результаты не соответствуют плану: {directory}")
    return summary


def load_status(identity: dict) -> dict:
    path = OUTPUT / "queue-status.json"
    if path.exists():
        status = json.loads(path.read_text(encoding="utf-8"))
        if any(status.get(key) != value for key, value in identity.items()):
            raise ValueError(
                "Исходники, базовый коммит или split отличаются от начатой очереди"
            )
        if [run["parameters"] for run in status["runs"]] != list(PLAN):
            raise ValueError("План отличается от начатой очереди")
        for run in status["runs"]:
            if run["state"] == "complete":
                validated_summary(
                    OUTPUT / run["output_dir"], run["parameters"], identity
                )
        return status
    if (OUTPUT / "neural").exists() or (OUTPUT / "preflight").exists():
        raise FileExistsError(f"В {OUTPUT} найдены результаты без queue-status.json")
    return {
        **identity,
        "phase": "post_test_validation_only",
        "state": "pending",
        "created_at": now(),
        "runs": [
            {"parameters": run, "state": "pending", "attempts": []} for run in PLAN
        ],
    }


def execute_run(run: dict, status: dict, environment: dict[str, str]) -> None:
    parameters = run["parameters"]
    directory = attempt_dir(OUTPUT / "neural" / parameters["trial"])
    relative_dir = directory.relative_to(OUTPUT).as_posix()
    attempt = {"output_dir": relative_dir, "state": "running", "started_at": now()}
    run["attempts"].append(attempt)
    run["state"] = "running"
    write_status(status)
    try:
        run_logged(
            build_train_command(parameters, directory, status["source_revision"]),
            directory / "train.log",
            environment,
        )
        summary = validated_summary(directory, parameters, status)
    except (Exception, KeyboardInterrupt) as error:
        attempt.update(state="failed", finished_at=now(), error=str(error))
        run["state"] = "failed"
        raise
    attempt.update(state="complete", finished_at=now())
    run.update(
        state="complete",
        output_dir=relative_dir,
        best_epoch=summary["best_epoch"],
        validation_macro_f1=summary["best_validation_metrics"]["macro_f1"],
        validation_accuracy=summary["best_validation_metrics"]["accuracy"],
    )
    write_status(status)


def execute_queue(
    identity: dict, snapshot: dict[str, bytes], *, resume_interrupted: bool
) -> None:
    with queue_lock():
        status = load_status(identity)
        status["source_archive"] = save_snapshot(
            snapshot, identity["source_code_sha256"]
        )
        if status["state"] == "complete":
            return
        if status["state"] == "running":
            if not resume_interrupted:
                raise RuntimeError(
                    "Предыдущая очередь была прервана. После завершения её дочерних "
                    "процессов запустите очередь с --resume-interrupted."
                )
            for run in status["runs"]:
                if run["state"] == "running":
                    run["attempts"][-1].update(state="interrupted", finished_at=now())
                    run["state"] = "failed"

        environment = os.environ.copy()
        environment["NAIL_REQUIRE_CUDA"] = "1"
        environment["NAIL_EXPECT_CODE_SHA256"] = identity["source_code_sha256"]
        status.update(state="running", started_at=now(), preflight="pending")
        status.pop("error", None)
        status.pop("finished_at", None)
        write_status(status)
        try:
            split_hash = hashlib.sha256(
                (ROOT / "data/splits/split.csv").read_bytes()
            ).hexdigest()
            if split_hash != EXPECTED_SPLIT_SHA256:
                raise ValueError(
                    f"Split отличается от исходного Windows split: {split_hash}"
                )
            log = attempt_dir(OUTPUT / "preflight") / "preflight.log"
            status["preflight_log"] = log.relative_to(OUTPUT).as_posix()
            write_status(status)
            run_logged(
                [sys.executable, "-u", "-m", "nail_nir.preflight", "--require-cuda"],
                log,
                environment,
            )
            status["preflight"] = "complete"
            write_status(status)
            for run in status["runs"]:
                if run["state"] != "complete":
                    execute_run(run, status, environment)
            status["state"] = "complete"
        except (Exception, KeyboardInterrupt) as error:
            status.update(state="failed", error=str(error))
            if status["preflight"] == "pending":
                status["preflight"] = "failed"
            raise
        finally:
            status["finished_at"] = now()
            write_status(status)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-revision", required=True, help="Базовый Git-коммит")
    parser.add_argument("--expect-code-sha256", help="Ожидаемый SHA-256 исходников")
    parser.add_argument("--resume-interrupted", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_revision):
        parser.error("--source-revision должен быть полным hash Git-коммита")
    snapshot = read_code_snapshot(ROOT)
    digest = code_sha256(snapshot)
    if args.expect_code_sha256 is not None and args.expect_code_sha256 != digest:
        parser.error(f"Исходники отличаются от ожидаемых: фактический SHA-256 {digest}")
    identity = {
        "source_revision": args.source_revision,
        "source_revision_kind": "snapshot_base",
        "source_code_sha256": digest,
        "split_sha256": EXPECTED_SPLIT_SHA256,
    }
    if args.dry_run:
        print(json.dumps({**identity, "runs": PLAN}, ensure_ascii=False, indent=2))
        return
    execute_queue(identity, snapshot, resume_interrupted=args.resume_interrupted)


if __name__ == "__main__":
    main()
