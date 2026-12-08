import json

import pytest

from agxcave.agxrl.lerobot.run_utils import resolve_dataset_task, resolve_hydra_config_path, resolve_pretrained_path
from agxcave.agxrl.training_paths import task_output_path


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("agxcave/BucketFilling-v0", "agxcave/BucketFilling-v0"),
        ("custom/BucketFilling-v0", "custom/BucketFilling-v0"),
        ("custom.registration:agxcave/BucketFilling-v0", "agxcave/BucketFilling-v0"),
    ],
)
def test_resolve_dataset_task_reads_collected_task_without_loading_dataset(monkeypatch, tmp_path, task, expected):
    monkeypatch.chdir(tmp_path)
    info_path = tmp_path / "datasets" / "agx" / "demo" / "meta" / "info.json"
    info_path.parent.mkdir(parents=True)
    info_path.write_text(json.dumps({"robot_type": task}), encoding="utf-8")

    assert resolve_dataset_task("datasets", "agx/demo") == expected


@pytest.mark.parametrize("info", [{}, {"robot_type": None}, {"robot_type": "franka"}, {"robot_type": 4}, []])
def test_resolve_dataset_task_explains_explicit_task_for_external_metadata(tmp_path, info):
    info_path = tmp_path / "demo" / "meta" / "info.json"
    info_path.parent.mkdir(parents=True)
    info_path.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="Set task=<task-id>"):
        resolve_dataset_task(str(tmp_path), "demo")


def test_resolve_dataset_task_explains_missing_metadata(tmp_path):
    with pytest.raises(ValueError, match="Set task=<task-id>"):
        resolve_dataset_task(str(tmp_path), "missing")


@pytest.mark.parametrize(
    "task",
    [
        "../Task-v0",
        "/agxcave/Task-v0",
        "agxcave/../Task-v0",
        "agxcave\\Task-v0",
        "C:/Task-v0",
        "agxcave/..",
        "agxcave/Task-v0.",
        "",
    ],
)
def test_task_output_path_rejects_invalid_or_escaping_paths(task):
    with pytest.raises(ValueError, match="Invalid task ID"):
        task_output_path(task)


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("agxcave/Task-v0", "Task-v0"),
        ("agxcave/Task-v1", "Task-v1"),
        ("Task-v0", "Task-v0"),
        ("custom/Task-v0", "custom/Task-v0"),
        ("agxcave_custom/Task-v0", "agxcave_custom/Task-v0"),
        ("custom.registration:agxcave/Task-v2", "Task-v2"),
        ("custom.registration:custom/Task-v2", "custom/Task-v2"),
    ],
)
def test_task_output_path_omits_only_default_namespace_and_import_prefix(task, expected):
    assert task_output_path(task) == expected


def test_resolve_pretrained_path_from_run_dir_defaults_to_last(tmp_path):
    pretrained_path = tmp_path / "run" / "train" / "checkpoints" / "last" / "pretrained_model"
    pretrained_path.mkdir(parents=True)

    resolved = resolve_pretrained_path(run_dir=tmp_path / "run", checkpoint="last", model_path=None)

    assert resolved == pretrained_path


def test_resolve_pretrained_path_from_run_dir_uses_checkpoint_name(tmp_path):
    pretrained_path = tmp_path / "run" / "train" / "checkpoints" / "010000" / "pretrained_model"
    pretrained_path.mkdir(parents=True)

    resolved = resolve_pretrained_path(run_dir=tmp_path / "run", checkpoint="010000", model_path=None)

    assert resolved == pretrained_path


def test_resolve_pretrained_path_accepts_direct_model_path(tmp_path):
    model_path = tmp_path / "pretrained_model"
    model_path.mkdir()

    resolved = resolve_pretrained_path(run_dir=None, checkpoint="last", model_path=model_path)

    assert resolved == model_path


def test_resolve_pretrained_path_rejects_ambiguous_inputs(tmp_path):
    model_path = tmp_path / "pretrained_model"
    model_path.mkdir()

    with pytest.raises(ValueError, match="either --run_dir or --model_path"):
        resolve_pretrained_path(run_dir=tmp_path / "run", checkpoint="last", model_path=model_path)


def test_resolve_pretrained_path_requires_model_source():
    with pytest.raises(ValueError, match="Pass either --run_dir or --model_path"):
        resolve_pretrained_path(run_dir=None, checkpoint="last", model_path=None)


def test_resolve_pretrained_path_keeps_legacy_pretrained_path_alias(tmp_path):
    pretrained_path = tmp_path / "pretrained_model"
    pretrained_path.mkdir()

    resolved = resolve_pretrained_path(run_dir=None, checkpoint="last", model_path=pretrained_path)

    assert resolved == pretrained_path


def test_resolve_pretrained_path_rejects_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="pretrained model directory"):
        resolve_pretrained_path(run_dir=tmp_path / "run", checkpoint="last", model_path=None)


def test_resolve_hydra_config_path(tmp_path):
    config_path = tmp_path / "run" / ".hydra" / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("policy:\n  type: act\n")

    config_dir, config_name, resolved_config_file = resolve_hydra_config_path(tmp_path / "run")

    assert config_dir == str(config_path.parent.resolve())
    assert config_name == "config"
    assert resolved_config_file == config_path


def test_resolve_hydra_config_path_rejects_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError, match="Hydra config"):
        resolve_hydra_config_path(tmp_path / "run")
