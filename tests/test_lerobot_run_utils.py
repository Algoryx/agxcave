import pytest

from agxcave.agxrl.lerobot.run_utils import resolve_hydra_config_path, resolve_pretrained_path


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
    config_path = tmp_path / "run" / "hydra" / ".hydra" / "config.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("policy:\n  type: act\n")

    config_dir, config_name, resolved_config_file = resolve_hydra_config_path(tmp_path / "run")

    assert config_dir == str(config_path.parent.resolve())
    assert config_name == "config"
    assert resolved_config_file == config_path


def test_resolve_hydra_config_path_rejects_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError, match="Hydra config"):
        resolve_hydra_config_path(tmp_path / "run")
