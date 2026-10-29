"""LeRobot recipes receive output defaults without requiring AGX or a Hydra block."""

import os
import subprocess
import sys
from pathlib import Path

import hydra
import pytest
import yaml
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf

from agxcave.agxrl.lerobot.run_utils import training_hydra_output


@pytest.fixture
def minimal_recipe(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    config_dir = tmp_path / "conf"
    config_dir.mkdir()
    (config_dir / "minimal.yaml").write_text(
        "policy:\n  type: act\ndataset_root: datasets\ndataset_id: agx/test\nseed: 1\n",
        encoding="utf-8",
    )
    info_file = tmp_path / "datasets" / "agx" / "test" / "meta" / "info.json"
    info_file.parent.mkdir(parents=True)
    info_file.write_text('{"robot_type": "agxcave/Task-v0"}', encoding="utf-8")
    return config_dir


def run_recipe(monkeypatch, config_dir, args):
    monkeypatch.setattr(sys, "argv", ["test", *args])
    runs: list[tuple[Path, Path]] = []

    @training_hydra_output()
    @hydra.main(version_base="1.3", config_path=str(config_dir), config_name="minimal")
    def run(cfg):
        runs.append((Path(HydraConfig.get().runtime.output_dir), Path.cwd()))

    run()
    return runs


@pytest.mark.parametrize("multirun", [False, True])
def test_minimal_recipe_gets_task_paths_and_metadata_without_hydra_settings(
    monkeypatch, tmp_path, minimal_recipe, multirun
):
    runs = run_recipe(monkeypatch, minimal_recipe, ["-m", "seed=1,2"] if multirun else [])

    assert len(runs) == (2 if multirun else 1)
    task_root = tmp_path / "agxcave_outputs" / "lerobot" / "act" / "agxcave" / "Task-v0"
    for run, cwd in runs:
        assert cwd == tmp_path
        assert run.parent.parent == task_root / "sweeps" if multirun else run.parent == task_root
        config = yaml.safe_load((run / ".hydra" / "config.yaml").read_text())
        assert {"task", "run_dir", "sweep_dir"}.issubset(config)
        assert config["policy"]["type"] == "act"
        metadata = yaml.safe_load((run / ".hydra" / "hydra.yaml").read_text())
        assert metadata["hydra"]["runtime"]["choices"]["hydra/output"] == "agxcave_lerobot"
        assert metadata["hydra"]["job"]["chdir"] is False
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("multirun", [False, True])
@pytest.mark.parametrize("direct_hydra", [False, True])
@pytest.mark.parametrize("yaml_override", [False, True])
def test_minimal_recipe_preserves_explicit_paths_without_task_metadata(
    monkeypatch, tmp_path, minimal_recipe, multirun, direct_hydra, yaml_override
):
    (tmp_path / "datasets" / "agx" / "test" / "meta" / "info.json").unlink()
    setting = "sweep" if multirun else "run"
    args = ["-m", "seed=1,2"] if multirun else []
    if yaml_override:
        file = minimal_recipe / "minimal.yaml"
        config = yaml.safe_load(file.read_text())
        if direct_hydra:
            config["hydra"] = {setting: {"dir": "selected"}}
        else:
            config[f"{setting}_dir"] = "selected"
        file.write_text(yaml.safe_dump(config), encoding="utf-8")
    else:
        key = f"hydra.{setting}.dir" if direct_hydra else f"{setting}_dir"
        args.append(f"{key}=selected")

    runs = run_recipe(monkeypatch, minimal_recipe, args)

    expected = [tmp_path / "selected" / str(index) for index in range(2)] if multirun else [tmp_path / "selected"]
    assert [run for run, _ in runs] == expected
    assert all((run / ".hydra" / "config.yaml").is_file() for run, _ in runs)
    assert not (tmp_path / "agxcave_outputs").exists()


@pytest.mark.parametrize("inherited", [False, True])
@pytest.mark.parametrize("multirun", [False, True])
@pytest.mark.parametrize("cli_override", [False, True])
def test_lerobot_yaml_output_group_and_cli_precedence(
    monkeypatch, tmp_path, minimal_recipe, inherited, multirun, cli_override
):
    group_dir = minimal_recipe / "hydra" / "output"
    group_dir.mkdir(parents=True)
    (group_dir / "my_layout.yaml").write_text(
        "# @package hydra\nrun:\n  dir: custom-output\nsweep:\n  dir: custom-sweep\n  subdir: job-${hydra.job.num}\n",
        encoding="utf-8",
    )
    file = minimal_recipe / "minimal.yaml"
    config = yaml.safe_load(file.read_text())
    config["defaults"] = ["_self_", {"override /hydra/output": "my_layout"}]
    if inherited:
        (minimal_recipe / "base.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        config = {"defaults": ["base", "_self_"]}
    file.write_text(yaml.safe_dump(config), encoding="utf-8")
    args = ["-m", "seed=1,2"] if multirun else []
    if cli_override:
        args.append("hydra/output=default")

    runs = run_recipe(monkeypatch, minimal_recipe, args)

    assert len(runs) == (2 if multirun else 1)
    if cli_override:
        expected_root = tmp_path / ("multirun" if multirun else "outputs")
        assert all(run.is_relative_to(expected_root) for run, _ in runs)
    else:
        expected = (
            [tmp_path / "custom-sweep" / f"job-{index}" for index in range(2)]
            if multirun
            else [tmp_path / "custom-output"]
        )
        assert [run for run, _ in runs] == expected
    assert not (tmp_path / "agxcave_outputs").exists()


def test_yaml_can_override_default_working_directory_behavior(monkeypatch, minimal_recipe):
    file = minimal_recipe / "minimal.yaml"
    config = yaml.safe_load(file.read_text())
    config["hydra"] = {"job": {"chdir": True}}
    file.write_text(yaml.safe_dump(config), encoding="utf-8")

    runs = run_recipe(monkeypatch, minimal_recipe, [])

    assert len(runs) == 1
    assert runs[0][0] == runs[0][1]


@pytest.mark.parametrize("composition_error", [False, True])
def test_lerobot_defaults_restore_hydra_root_config(monkeypatch, minimal_recipe, composition_error):
    store = ConfigStore.instance()
    before = OmegaConf.to_container(store.load("hydra/config.yaml").node, resolve=False)
    if composition_error:
        with pytest.raises(ConfigCompositionException):
            run_recipe(monkeypatch, minimal_recipe, ["missing=1"])
    else:
        run_recipe(monkeypatch, minimal_recipe, [])
    after = OmegaConf.to_container(store.load("hydra/config.yaml").node, resolve=False)
    assert after == before


def test_lerobot_configuration_defaults_work_without_agx(tmp_path):
    config_dir = tmp_path / "conf"
    config_dir.mkdir()
    (config_dir / "minimal.yaml").write_text(
        "policy:\n  type: act\ndataset_root: datasets\ndataset_id: agx/demo\n", encoding="utf-8"
    )
    child_env = {key: value for key, value in os.environ.items() if not key.startswith("AGX") and key != "PYTHONPATH"}
    sdk_root = os.environ.get("AGX_DIR")
    if sdk_root:
        child_env["PATH"] = os.pathsep.join(
            part for part in child_env.get("PATH", "").split(os.pathsep) if not Path(part).is_relative_to(sdk_root)
        )
    bootstrap = """
import sys

class BlockSimulationImports:
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.startswith('agx') and not fullname.startswith('agxcave')) or fullname.startswith(('agxcave.agxenvs', 'agxcave.agxtasks')):
            raise RuntimeError('LeRobot startup tried to import simulation module: ' + fullname)

sys.meta_path.insert(0, BlockSimulationImports())
import hydra
from agxcave.agxrl.lerobot.run_utils import training_hydra_output

config_dir = sys.argv.pop(1)

@training_hydra_output()
@hydra.main(version_base='1.3', config_path=config_dir, config_name='minimal')
def run(cfg):
    raise AssertionError('This check should display configuration, not start training')

run()
"""
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "faulthandler",
            "-u",
            "-c",
            bootstrap,
            str(config_dir),
            "--cfg",
            "job",
            "--resolve",
            "dataset_id=agx/demo",
            "task=agxcave/Task-v0",
        ],
        cwd=tmp_path,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    config = yaml.safe_load(result.stdout)
    assert config["task"] == "agxcave/Task-v0"
    assert Path(config["run_dir"]).parent == Path("agxcave_outputs/lerobot/act/agxcave/Task-v0")
    assert not (tmp_path / "datasets").exists()
