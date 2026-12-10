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


@pytest.mark.parametrize("mode", ["default", "overwrite"])
def test_distributed_output_requires_explicit_directory_without_overwrite(monkeypatch, tmp_path, minimal_recipe, mode):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    # This check must fail before any rendezvous or training starts.
    monkeypatch.delenv("MASTER_ADDR", raising=False)
    monkeypatch.delenv("MASTER_PORT", raising=False)
    args = []
    if mode == "overwrite":
        args += ["run_dir=selected", "+on_exist=overwrite"]
    message = "explicit shared" if mode == "default" else "overwrite"
    with pytest.raises(SystemExit, match=message):
        run_recipe(monkeypatch, minimal_recipe, args)
    assert not list(tmp_path.rglob(".hydra"))


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("sweep_dir", [False, True])
def test_distributed_multirun_is_rejected_before_training(monkeypatch, tmp_path, minimal_recipe, rank, sweep_dir):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", str(rank))
    args = ["-m", "seed=1,2"]
    if sweep_dir:
        args.append("sweep_dir=selected")

    with pytest.raises(SystemExit, match="Hydra"):
        run_recipe(monkeypatch, minimal_recipe, args)

    assert not list(tmp_path.rglob(".hydra"))
    assert not (tmp_path / "selected").exists()


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("direct_hydra", [False, True])
def test_distributed_explicit_directory_needs_no_output_rendezvous(
    monkeypatch, tmp_path, minimal_recipe, rank, direct_hydra
):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.delenv("MASTER_ADDR", raising=False)
    monkeypatch.delenv("MASTER_PORT", raising=False)
    option = "hydra.run.dir" if direct_hydra else "run_dir"
    runs = run_recipe(monkeypatch, minimal_recipe, [f"{option}=selected"])
    assert runs == [(tmp_path / "selected", tmp_path)]
    assert (tmp_path / "selected" / ".hydra" / "config.yaml").exists() == (rank == 0)


@pytest.mark.parametrize("multirun", [False, True])
def test_minimal_recipe_gets_task_paths_and_metadata_without_hydra_settings(
    monkeypatch, tmp_path, minimal_recipe, multirun
):
    runs = run_recipe(monkeypatch, minimal_recipe, ["-m", "seed=1,2"] if multirun else [])

    assert len(runs) == (2 if multirun else 1)
    task_root = tmp_path / "agxcave_outputs" / "lerobot" / "act" / "Task-v0"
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


def snapshot_files(directory):
    return {
        path.relative_to(directory): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("multirun", [False, True])
@pytest.mark.parametrize("chdir", [False, True])
@pytest.mark.parametrize("metadata_subdir", [".hydra", "metadata", "null"])
def test_rejected_run_preserves_existing_metadata_and_training_files(
    monkeypatch, tmp_path, minimal_recipe, multirun, chdir, metadata_subdir
):
    args = ["-m", "seed=1,2", "sweep_dir=selected"] if multirun else ["run_dir=selected"]
    args += [f"hydra.job.chdir={str(chdir).lower()}", f"hydra.output_subdir={metadata_subdir}"]
    runs = run_recipe(monkeypatch, minimal_recipe, args)
    for run, _ in runs:
        checkpoint = run / "train" / "checkpoints" / "model"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"existing model")
    before = snapshot_files(tmp_path / "selected")
    original_runtime = HydraConfig.instance().cfg
    original_root = OmegaConf.to_container(ConfigStore.instance().load("hydra/config.yaml").node, resolve=False)

    with pytest.raises(SystemExit, match="already exists"):
        run_recipe(monkeypatch, minimal_recipe, [*args, "policy.type=diffusion"])

    assert snapshot_files(tmp_path / "selected") == before
    assert Path.cwd() == tmp_path
    assert HydraConfig.instance().cfg is original_runtime
    assert OmegaConf.to_container(ConfigStore.instance().load("hydra/config.yaml").node, resolve=False) == original_root


@pytest.mark.parametrize("mode", ["overwrite", "resume"])
@pytest.mark.parametrize("multirun", [False, True])
def test_existing_run_is_allowed_for_overwrite_or_resume(monkeypatch, tmp_path, minimal_recipe, mode, multirun):
    args = ["-m", "seed=1,2", "sweep_dir=selected"] if multirun else ["run_dir=selected"]
    original_runs = run_recipe(monkeypatch, minimal_recipe, args)
    for run, _ in original_runs:
        model = run / "train" / "model"
        model.parent.mkdir()
        model.write_bytes(b"existing model")
    option = "+on_exist=overwrite" if mode == "overwrite" else "+resume_from=checkpoint"

    runs = run_recipe(monkeypatch, minimal_recipe, [*args, "seed=2,3" if multirun else "seed=2", option])

    assert runs == original_runs
    for index, (run, _) in enumerate(runs):
        assert (run / "train" / "model").read_bytes() == b"existing model"
        assert yaml.safe_load((run / ".hydra" / "config.yaml").read_text())["seed"] == 2 + index


def test_sweep_collision_is_rejected_before_any_job_or_sweep_metadata_is_written(monkeypatch, tmp_path, minimal_recipe):
    sweep = tmp_path / "selected"
    occupied_job = sweep / "1"
    model = occupied_job / "train" / "model"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"existing model")
    (sweep / "multirun.yaml").write_text("previous sweep", encoding="utf-8")
    before = snapshot_files(sweep)

    with pytest.raises(SystemExit, match="already exists"):
        run_recipe(monkeypatch, minimal_recipe, ["-m", "seed=1,2", "sweep_dir=selected"])

    assert snapshot_files(sweep) == before
    assert not (sweep / "0").exists()


def test_sweep_jobs_must_have_distinct_destinations(monkeypatch, tmp_path, minimal_recipe):
    with pytest.raises(SystemExit, match="unique directory per job"):
        run_recipe(monkeypatch, minimal_recipe, ["-m", "seed=1,2", "sweep_dir=selected", "hydra.sweep.subdir=same"])

    assert not (tmp_path / "selected").exists()


def test_sweep_can_explicitly_overwrite_a_shared_destination(monkeypatch, tmp_path, minimal_recipe):
    runs = run_recipe(
        monkeypatch,
        minimal_recipe,
        ["-m", "seed=1,2", "sweep_dir=selected", "hydra.sweep.subdir=same", "+on_exist=overwrite"],
    )

    run = tmp_path / "selected" / "same"
    assert [path for path, _ in runs] == [run, run]
    assert yaml.safe_load((run / ".hydra" / "config.yaml").read_text())["seed"] == 2


@pytest.mark.parametrize("multirun", [False, True])
def test_collision_guard_uses_custom_yaml_output_group(monkeypatch, tmp_path, minimal_recipe, multirun):
    group_dir = minimal_recipe / "hydra" / "output"
    group_dir.mkdir(parents=True)
    (group_dir / "selected.yaml").write_text(
        "# @package hydra\nrun:\n  dir: selected\nsweep:\n  dir: selected\n  subdir: ${hydra.job.num}\n",
        encoding="utf-8",
    )
    file = minimal_recipe / "minimal.yaml"
    config = yaml.safe_load(file.read_text())
    config["defaults"] = ["_self_", {"override /hydra/output": "selected"}]
    file.write_text(yaml.safe_dump(config), encoding="utf-8")
    args = ["-m", "seed=1,2"] if multirun else []
    for run, _ in run_recipe(monkeypatch, minimal_recipe, args):
        (run / "train").mkdir()
    before = snapshot_files(tmp_path / "selected")

    with pytest.raises(SystemExit, match="already exists"):
        run_recipe(monkeypatch, minimal_recipe, [*args, "policy.type=diffusion"])

    assert snapshot_files(tmp_path / "selected") == before


def test_collision_guard_preserves_user_callbacks(monkeypatch, minimal_recipe):
    file = minimal_recipe / "minimal.yaml"
    config = yaml.safe_load(file.read_text())
    config["hydra"] = {"callbacks": {"user_callback": {"_target_": "hydra.experimental.callback.Callback"}}}
    file.write_text(yaml.safe_dump(config), encoding="utf-8")

    run = run_recipe(monkeypatch, minimal_recipe, [])[0][0]

    metadata = yaml.safe_load((run / ".hydra" / "hydra.yaml").read_text())
    assert {"agxcave_output_guard", "user_callback"}.issubset(metadata["hydra"]["callbacks"])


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
    assert Path(config["run_dir"]).parent == Path("agxcave_outputs/lerobot/act/Task-v0")
    assert not (tmp_path / "datasets").exists()
