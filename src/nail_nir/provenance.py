"""Фиксация фактических исходников и конфигураций нейросетевого обучения."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

TRAINING_MODULES = (
    "__init__",
    "baseline",
    "data",
    "models",
    "preflight",
    "preprocessing",
    "provenance",
    "train",
)


def read_code_snapshot(root: Path) -> dict[str, bytes]:
    paths = [root / "src" / "nail_nir" / f"{name}.py" for name in TRAINING_MODULES]
    paths.extend((root / "configs").rglob("*.yaml"))
    paths.extend(
        root / path
        for path in (
            "scripts/queue_followup_study.py",
            "scripts/start_followup.ps1",
            "pyproject.toml",
            "uv.lock",
        )
    )
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in paths}


def code_sha256(snapshot: dict[str, bytes]) -> str:
    file_hashes = {
        path: hashlib.sha256(contents).hexdigest()
        for path, contents in snapshot.items()
    }
    manifest = json.dumps(file_hashes, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()
