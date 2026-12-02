"""Последовательно выполнить четыре опыта learning rate на Windows-ПК.

План фиксирован: ResNet18 и EfficientNet-B0, по два новых learning rate,
seed 42 и включённая аугментация. Логи и статус остаются на ПК после SSH-сеанса.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "lr_search"
PLAN = (
    ("resnet18", "3e-5", "0.00003"),
    ("resnet18", "3e-4", "0.0003"),
    ("efficientnet_b0", "3e-5", "0.00003"),
    ("efficientnet_b0", "3e-4", "0.0003"),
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


def run_logged(command: list[str], log_path: Path, environment: dict[str, str]) -> int:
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
    return result.returncode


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
            "learning_rate": rate,
            "seed": 42,
            "augmentation_enabled": True,
            "trial": f"{model}_lr_{label.replace('-', '_')}",
            "state": "pending",
            "log": str(OUTPUT / f"{model}_lr_{label}.log"),
        }
        for model, label, rate in PLAN
    ]
    if args.dry_run:
        print(json.dumps(runs, ensure_ascii=False, indent=2))
        return

    environment = os.environ.copy()
    environment["NAIL_REQUIRE_CUDA"] = "1"
    status = {
        "source_revision": args.source_revision,
        "state": "running",
        "started_at": now(),
        "preflight": "pending",
        "runs": runs,
    }
    write_status(status)
    preflight = run_logged(
        [sys.executable, "-u", "-m", "nail_nir.preflight", "--require-cuda"],
        OUTPUT / "preflight.log",
        environment,
    )
    status["preflight"] = "complete" if preflight == 0 else "failed"
    write_status(status)
    if preflight != 0:
        status["state"] = "failed"
        status["finished_at"] = now()
        write_status(status)
        raise SystemExit(preflight)

    for run in runs:
        run["state"] = "running"
        run["started_at"] = now()
        write_status(status)
        command = [
            sys.executable,
            "-u",
            "-m",
            "nail_nir.train",
            f"model={run['model']}",
            f"model.learning_rate={run['learning_rate']}",
            f"train.seed={run['seed']}",
            f"trial={run['trial']}",
            f"source_revision={args.source_revision}",
            "preprocessing.augmentation.enabled=true",
        ]
        returncode = run_logged(command, Path(run["log"]), environment)
        run["returncode"] = returncode
        run["finished_at"] = now()
        run["state"] = "complete" if returncode == 0 else "failed"
        write_status(status)
        if returncode != 0:
            status["state"] = "failed"
            status["finished_at"] = now()
            write_status(status)
            raise SystemExit(returncode)

    status["state"] = "complete"
    status["finished_at"] = now()
    write_status(status)


if __name__ == "__main__":
    main()
