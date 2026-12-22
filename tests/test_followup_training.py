"""Проверки распределения выборки и сохранности результатов очереди."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from runpy import run_path

import pytest
import torch
from torch.utils.data import DataLoader

from nail_nir.provenance import code_sha256
from nail_nir.train import build_train_sampler


def test_source_sampling_has_uniform_source_weights_and_fixed_epoch_budget():
    source_ids = ["single", "double", "double", "triple", "triple", "triple"]
    sampler = build_train_sampler(source_ids, "sources", 42)
    assert sampler is not None
    totals = Counter()
    for source_id, weight in zip(source_ids, sampler.weights.tolist(), strict=True):
        totals[source_id] += weight
    assert totals == pytest.approx({"single": 1.0, "double": 1.0, "triple": 1.0})
    assert sampler.weights.tolist() == pytest.approx(
        [1.0, 0.5, 0.5, 1 / 3, 1 / 3, 1 / 3]
    )
    assert sampler.replacement
    assert len(sampler) == len(source_ids)

    first_epoch = list(sampler)
    second_epoch = list(sampler)
    repeated = build_train_sampler(source_ids, "sources", 42)
    assert list(repeated) == first_epoch
    assert list(repeated) == second_epoch
    assert second_epoch != first_epoch


def test_image_sampling_preserves_the_previous_shuffle_sequence():
    images = list(range(10))
    sampler = build_train_sampler(list(map(str, images)), "images", 42)
    assert sampler is None
    previous = DataLoader(
        images, batch_size=3, shuffle=True, generator=torch.Generator().manual_seed(42)
    )
    current = DataLoader(
        images,
        batch_size=3,
        shuffle=sampler is None,
        sampler=sampler,
        generator=torch.Generator().manual_seed(42),
    )
    for _ in range(2):
        assert [batch.tolist() for batch in current] == [
            batch.tolist() for batch in previous
        ]
    with pytest.raises(ValueError, match="train.sampling"):
        build_train_sampler(["source"], "invalid", 42)


@pytest.fixture
def queue(tmp_path, monkeypatch):
    namespace = run_path(
        str(Path(__file__).resolve().parents[1] / "scripts" / "queue_followup_study.py")
    )
    execute = namespace["execute_queue"]
    module = execute.__globals__
    output = tmp_path / "artifacts" / "followup_2026-12-09"
    split = tmp_path / "data" / "splits" / "split.csv"
    split.parent.mkdir(parents=True)
    split.write_bytes(b"fixture split")
    snapshot = {"src/nail_nir/train.py": b"training source"}
    sha = hashlib.sha256(split.read_bytes()).hexdigest()
    monkeypatch.setitem(module, "ROOT", tmp_path)
    monkeypatch.setitem(module, "OUTPUT", output)
    monkeypatch.setitem(module, "EXPECTED_SPLIT_SHA256", sha)
    identity = {
        "source_revision": "a" * 40,
        "source_revision_kind": "snapshot_base",
        "source_code_sha256": code_sha256(snapshot),
        "split_sha256": sha,
    }
    return execute, module, output, split, identity, snapshot


def test_queue_resumes_failed_runs_without_overwriting_completed_outputs(
    queue, monkeypatch
):
    execute, module, output, _, identity, snapshot = queue
    launched = []
    failed_trial = module["PLAN"][1]["trial"]
    trial_parameters = {run["trial"]: run for run in module["PLAN"]}

    def fake_run(command, log, environment):
        assert environment["NAIL_REQUIRE_CUDA"] == "1"
        assert environment["NAIL_EXPECT_CODE_SHA256"] == identity["source_code_sha256"]
        assert command[2] == "-m"
        log.write_text("start", encoding="utf-8")
        if command[3] == "nail_nir.preflight":
            assert command[-1] == "--require-cuda"
            launched.append("preflight")
            return
        assert command[3] == "nail_nir.train"
        assert "--partition" not in command
        trial = next(
            value.removeprefix("trial=")
            for value in command
            if value.startswith("trial=")
        )
        launched.append(trial)
        if trial == failed_trial and launched.count(failed_trial) == 1:
            log.write_text("CUDA out of memory", encoding="utf-8")
            raise RuntimeError("CUDA out of memory")
        parameters = trial_parameters[trial]
        directory = log.parent
        for filename in ("best.pt", "history.json", "validation_predictions.csv"):
            (directory / filename).write_text(trial, encoding="utf-8")
        summary = {
            **identity,
            "trial": trial,
            "model": parameters["model"],
            "seed": 42,
            "sampling": parameters["sampling"],
            "device": "cuda",
            "smoke": False,
            "best_epoch": 2,
            "best_validation_metrics": {"macro_f1": 0.8, "accuracy": 0.81},
            "train_images": 4,
            "train_samples_per_epoch": 4,
            "config": {
                "train": {"epochs": parameters["epochs"]},
                "preprocessing": {"image_size": parameters["image_size"]},
                "model": {
                    "learning_rate": parameters["learning_rate"],
                    "batch_size": 16,
                },
            },
        }
        (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    monkeypatch.setitem(module, "run_logged", fake_run)
    status_path = output / "queue-status.json"
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        execute(identity, snapshot, resume_interrupted=False)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert [run["state"] for run in status["runs"]] == ["complete", "failed", "pending"]
    first_checkpoint = output / status["runs"][0]["output_dir"] / "best.pt"
    previous_time = first_checkpoint.stat().st_mtime_ns
    failed_log = output / status["runs"][1]["attempts"][0]["output_dir"] / "train.log"

    execute(identity, snapshot, resume_interrupted=False)
    completed = json.loads(status_path.read_text(encoding="utf-8"))
    assert completed["state"] == "complete"
    assert len(completed["runs"][1]["attempts"]) == 2
    assert all(run["state"] == "complete" for run in completed["runs"])
    assert first_checkpoint.stat().st_mtime_ns == previous_time
    assert failed_log.read_text(encoding="utf-8") == "CUDA out of memory"
    assert launched == [
        "preflight",
        module["PLAN"][0]["trial"],
        failed_trial,
        "preflight",
        failed_trial,
        module["PLAN"][2]["trial"],
    ]

    execute(identity, snapshot, resume_interrupted=False)
    assert launched.count("preflight") == 2
    assert (output / completed["source_archive"]).is_file()
    with pytest.raises(ValueError, match="отличаются от начатой очереди"):
        execute(
            {**identity, "source_code_sha256": "b" * 64},
            snapshot,
            resume_interrupted=False,
        )


def test_queue_rejects_a_different_split_before_launch(queue, monkeypatch):
    execute, module, output, split, identity, snapshot = queue
    split.write_bytes(b"different split")

    def unexpected_launch(*args):
        pytest.fail("Preflight or training launched with the wrong split")

    monkeypatch.setitem(module, "run_logged", unexpected_launch)
    with pytest.raises(ValueError, match="Split отличается"):
        execute(identity, snapshot, resume_interrupted=False)
    status = json.loads((output / "queue-status.json").read_text(encoding="utf-8"))
    assert status["state"] == status["preflight"] == "failed"
    assert all(run["state"] == "pending" for run in status["runs"])
