"""Exercise Hydra startup and actual SB3 artifact/logger plumbing without AGX training."""

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import yaml
from gymnasium.envs.registration import EnvSpec
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxrl.sb3.utils import setup_training_directory
from agxcave.cli import train_impl
from agxcave.cli.train_cli import configure_parser


pytestmark = pytest.mark.usefixtures("preserve_logging")


@configclass
class ArtifactEnvCfg(ConfigBase):
    sim: SimulationCfg = SimulationCfg()


def artifact_agent_cfg() -> dict[str, object]:
    return {
        "experiment_name": "artifact-test",
        "seed": 1,
        "num_envs": 1,
        "device": "cpu",
        "total_timesteps": 2,
        "normalize_obs": True,
        "policy": "MlpPolicy",
        "learning_rate": 0.0003,
        "n_steps": 2,
        "batch_size": 2,
        "n_epochs": 1,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "policy_kwargs": {"net_arch": [8]},
    }


def artifact_sac_agent_cfg() -> dict[str, object]:
    return {
        "experiment_name": "artifact-test",
        "seed": 1,
        "num_envs": 1,
        "device": "cpu",
        "total_timesteps": 2,
        "normalize_obs": True,
        "policy": "MlpPolicy",
        "learning_rate": 0.0003,
        "buffer_size": 100,
        "learning_starts": 0,
        "batch_size": 2,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
        "ent_coef": "auto",
        "target_entropy": "auto",
        "policy_kwargs": {"net_arch": [8]},
    }


@pytest.fixture
def artifact_task(monkeypatch, tmp_path):
    task = "agxcave/ArtifactPathsTest-v0"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    monkeypatch.setitem(
        gym.registry,
        task,
        EnvSpec(
            id=task,
            entry_point="agxcave.agxenvs:ManagerBasedEnv",
            kwargs={
                "env_cfg_entry_point": f"{__name__}:ArtifactEnvCfg",
                "sb3_ppo_cfg_entry_point": f"{__name__}:artifact_agent_cfg",
                "sb3_sac_cfg_entry_point": f"{__name__}:artifact_sac_agent_cfg",
            },
        ),
    )
    try:
        yield task
    finally:
        # Hydra registers its built-in plugin configs lazily on the first run.
        # Remove only our task; restoring the whole store loses those configs
        # while Hydra's plugin registry still considers them initialized.
        ConfigStore.instance().repo.get("agxcave", {}).pop("ArtifactPathsTest-v0.yaml", None)


def select_runs(monkeypatch, task, cli_args):
    runs: list[Path] = []

    def capture_run(env_cfg, agent_cfg, args):
        run = Path(setup_training_directory())
        train_impl._save_resolved_configs(str(run), env_cfg, agent_cfg)
        assert run == Path(HydraConfig.get().runtime.output_dir)
        runs.append(run)

    monkeypatch.setattr(train_impl, "_run_sb3_training", capture_run)
    train_impl.main(configure_parser().parse_args([task, *cli_args]))
    return runs


@pytest.mark.parametrize("chdir", [False, True])
def test_sb3_default_run_keeps_hydra_and_effective_configs_together(monkeypatch, tmp_path, artifact_task, chdir):
    original_argv = sys.argv.copy()
    runs = select_runs(monkeypatch, artifact_task, ["--hydra-override", f"hydra.job.chdir={str(chdir).lower()}"])

    assert len(runs) == 1
    run = runs[0]
    assert run.parent == tmp_path / "agxcave_outputs" / "sb3" / "ArtifactPathsTest-v0" / "artifact-test"
    assert (run / ".hydra" / "config.yaml").is_file()
    assert (run / ".hydra" / "overrides.yaml").is_file()
    assert (run / "env.yaml").is_file()
    assert yaml.safe_load((run / "agent.yaml").read_text())["seed"] == 1
    assert not (tmp_path / "outputs").exists()
    assert not (tmp_path / "logs").exists()
    assert Path.cwd() == tmp_path
    assert sys.argv == original_argv


@pytest.mark.parametrize(
    ("other_task", "other_folder"),
    [
        ("agxcave/ArtifactPathsTest-v1", "ArtifactPathsTest-v1"),
        ("other/ArtifactPathsTest-v0", "other/ArtifactPathsTest-v0"),
    ],
)
def test_sb3_same_experiment_keeps_task_versions_and_namespaces_separate(
    monkeypatch, tmp_path, artifact_task, other_task, other_folder
):
    monkeypatch.setitem(
        gym.registry,
        other_task,
        EnvSpec(
            id=other_task, entry_point="agxcave.agxenvs:ManagerBasedEnv", kwargs=gym.spec(artifact_task).kwargs.copy()
        ),
    )
    try:
        first = select_runs(monkeypatch, artifact_task, [])[0]
        second = select_runs(monkeypatch, other_task, [])[0]
    finally:
        namespace, name = other_task.split("/")
        ConfigStore.instance().repo.get(namespace, {}).pop(f"{name}.yaml", None)

    output_root = tmp_path / "agxcave_outputs" / "sb3"
    assert first.parent == output_root / "ArtifactPathsTest-v0" / "artifact-test"
    assert second.parent == output_root / other_folder / "artifact-test"
    assert first.parent != second.parent
    assert (first / ".hydra" / "config.yaml").is_file()
    assert (second / ".hydra" / "config.yaml").is_file()


def test_sb3_same_task_groups_experiments_under_task(monkeypatch, tmp_path, artifact_task):
    baseline = select_runs(monkeypatch, artifact_task, [])[0]
    tuned = select_runs(monkeypatch, artifact_task, ["--hydra-override", "agent.experiment_name=tuned"])[0]

    task_root = tmp_path / "agxcave_outputs" / "sb3" / "ArtifactPathsTest-v0"
    assert baseline.parent == task_root / "artifact-test"
    assert tuned.parent == task_root / "tuned"
    assert yaml.safe_load((baseline / "agent.yaml").read_text())["experiment_name"] == "artifact-test"
    assert yaml.safe_load((tuned / "agent.yaml").read_text())["experiment_name"] == "tuned"


@pytest.mark.parametrize("absolute", [False, True])
def test_sb3_explicit_hydra_run_dir_wins(monkeypatch, tmp_path, artifact_task, absolute):
    destination = tmp_path / "selected" if absolute else Path("selected")
    runs = select_runs(monkeypatch, artifact_task, ["--hydra-override", f"hydra.run.dir={destination.as_posix()}"])

    assert runs == [tmp_path / "selected"]
    assert not (tmp_path / "agxcave_outputs").exists()


def test_sb3_explicit_hydra_output_group_is_preserved(monkeypatch, tmp_path, artifact_task):
    runs = select_runs(monkeypatch, artifact_task, ["--hydra-override", "hydra/output=default"])
    assert runs[0].is_relative_to(tmp_path / "outputs")
    assert not (tmp_path / "agxcave_outputs").exists()


def test_sb3_custom_config_output_path_wins(monkeypatch, tmp_path, artifact_task):
    config_dir = tmp_path / "conf"
    config_dir.mkdir()
    (config_dir / "custom.yaml").write_text(
        f"defaults:\n  - /{artifact_task}\n  - _self_\nhydra:\n  run:\n    dir: custom\n",
        encoding="utf-8",
    )
    runs = select_runs(
        monkeypatch,
        artifact_task,
        ["--hydra-config-path", str(config_dir), "--hydra-config-name", "custom"],
    )

    assert runs == [tmp_path / "custom"]
    assert (runs[0] / ".hydra" / "config.yaml").is_file()


@pytest.mark.parametrize("output_group", ["my_layout", "default"])
@pytest.mark.parametrize("inherited", [False, True])
@pytest.mark.parametrize("multirun", [False, True])
@pytest.mark.parametrize("cli_override", [False, True])
def test_sb3_yaml_output_group_and_cli_precedence(
    monkeypatch, tmp_path, artifact_task, output_group, inherited, multirun, cli_override
):
    config_dir = tmp_path / "conf"
    output_dir = config_dir / "hydra" / "output"
    output_dir.mkdir(parents=True)
    (output_dir / "my_layout.yaml").write_text(
        "# @package hydra\nrun:\n  dir: custom-output\nsweep:\n  dir: custom-sweeps\n  subdir: job-${hydra.job.num}\n",
        encoding="utf-8",
    )
    config = f"defaults:\n  - /{artifact_task}\n  - _self_\n  - override /hydra/output: {output_group}\n"
    if inherited:
        (config_dir / "base.yaml").write_text(config, encoding="utf-8")
        config = "defaults:\n  - base\n  - _self_\n"
    (config_dir / "custom.yaml").write_text(config, encoding="utf-8")
    cli_args = ["--hydra-config-path", str(config_dir), "--hydra-config-name", "custom"]
    if multirun:
        cli_args += ["--hydra-multirun", "--hydra-override", "agent.seed=1,2"]
    if cli_override:
        output_group = "default" if output_group == "my_layout" else "my_layout"
        cli_args += ["--hydra-override", f"hydra/output={output_group}"]

    runs = select_runs(monkeypatch, artifact_task, cli_args)

    if output_group == "my_layout":
        expected = (
            [tmp_path / "custom-sweeps" / f"job-{index}" for index in range(2)]
            if multirun
            else [tmp_path / "custom-output"]
        )
        assert runs == expected
    else:
        expected_root = tmp_path / ("multirun" if multirun else "outputs")
        assert all(run.is_relative_to(expected_root) for run in runs)
        assert len(runs) == (2 if multirun else 1)
    for run in runs:
        hydra_metadata = yaml.safe_load((run / ".hydra" / "hydra.yaml").read_text())
        assert hydra_metadata["hydra"]["runtime"]["choices"]["hydra/output"] == output_group
        assert (run / "env.yaml").is_file()
    assert not (tmp_path / "agxcave_outputs").exists()


@pytest.mark.parametrize("composition_error", [False, True])
def test_sb3_training_output_default_is_scoped_to_training(monkeypatch, artifact_task, composition_error):
    store = ConfigStore.instance()
    before = OmegaConf.to_container(store.load("hydra/config.yaml").node, resolve=False)

    if composition_error:
        with pytest.raises(ConfigCompositionException):
            select_runs(monkeypatch, artifact_task, ["--hydra-override", "missing=1"])
    else:
        select_runs(monkeypatch, artifact_task, [])

    after = OmegaConf.to_container(store.load("hydra/config.yaml").node, resolve=False)
    assert after == before


@pytest.mark.parametrize("metadata_subdir", ["metadata", "null"])
def test_sb3_respects_hydra_metadata_location(monkeypatch, tmp_path, artifact_task, metadata_subdir):
    runs = select_runs(
        monkeypatch,
        artifact_task,
        ["--hydra-override", "hydra.run.dir=selected", "--hydra-override", f"hydra.output_subdir={metadata_subdir}"],
    )
    assert runs == [tmp_path / "selected"]
    if metadata_subdir == "null":
        assert not (runs[0] / ".hydra").exists()
    else:
        assert (runs[0] / metadata_subdir / "config.yaml").is_file()


@pytest.mark.parametrize("explicit", [False, True])
def test_sb3_multirun_keeps_each_job_together(monkeypatch, tmp_path, artifact_task, explicit):
    cli_args = ["--hydra-multirun", "--hydra-override", "agent.seed=1,2"]
    if explicit:
        cli_args += [
            "--hydra-override",
            "hydra.sweep.dir=selected-sweep",
            "--hydra-override",
            "hydra.sweep.subdir=job-${hydra.job.num}",
        ]
    runs = select_runs(monkeypatch, artifact_task, cli_args)

    assert len(runs) == 2
    sweep_dir = runs[0].parent
    assert runs[1].parent == sweep_dir
    if explicit:
        assert sweep_dir == tmp_path / "selected-sweep"
        assert [run.name for run in runs] == ["job-0", "job-1"]
    else:
        assert sweep_dir.parent == (
            tmp_path / "agxcave_outputs" / "sb3" / "ArtifactPathsTest-v0" / "artifact-test" / "sweeps"
        )
        assert [run.name for run in runs] == ["0", "1"]
    for seed, run in enumerate(runs, 1):
        assert (run / ".hydra" / "config.yaml").is_file()
        assert yaml.safe_load((run / "agent.yaml").read_text())["seed"] == seed
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("multirun", [False, True])
def test_sb3_reusing_destination_does_not_replace_models_or_effective_configs(
    monkeypatch, tmp_path, artifact_task, multirun
):
    cli_args = (
        ["--hydra-multirun", "--hydra-override", "hydra.sweep.dir=selected", "--hydra-override", "agent.seed=1,2"]
        if multirun
        else ["--hydra-override", "hydra.run.dir=selected"]
    )
    run = select_runs(monkeypatch, artifact_task, cli_args)[0]
    model = run / "final_model.zip"
    model.write_bytes(b"previous model")
    saved_agent = (run / "agent.yaml").read_bytes()
    destination = tmp_path / "selected"
    before = {
        path.relative_to(destination): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in destination.rglob("*")
        if path.is_file()
    }

    with pytest.raises(SystemExit, match="already contains artifacts"):
        select_runs(
            monkeypatch,
            artifact_task,
            [*cli_args, "--hydra-override", "agent.seed=3,4" if multirun else "agent.seed=2"],
        )

    assert model.read_bytes() == b"previous model"
    assert (run / "agent.yaml").read_bytes() == saved_agent
    assert {
        path.relative_to(destination): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in destination.rglob("*")
        if path.is_file()
    } == before


@pytest.mark.parametrize(("algorithm", "model_class"), [("PPO", PPO), ("SAC", SAC)])
@pytest.mark.parametrize(
    ("resume", "checkpoint_seed"),
    [(False, None), (True, None), (True, 7)],
    ids=["fresh", "unseeded-checkpoint", "seeded-checkpoint"],
)
def test_sb3_training_saves_models_configs_normalization_and_tensorboard_in_selected_run(
    monkeypatch, tmp_path, artifact_task, algorithm, model_class, resume, checkpoint_seed
):
    """Use real SB3 save/load/logger setup, replacing only simulation and learning."""
    run_seed = 1234
    source_dir = tmp_path / "legacy" / "logs" / "sb3" / "old-run"
    if resume:
        source_dir.mkdir(parents=True)
        source_env = VecNormalize(DummyVecEnv([lambda: gym.make("Pendulum-v1")]))
        try:
            model_kwargs: dict[str, str | int | None] = {
                "tensorboard_log": str(source_dir),
                "device": "cpu",
                "seed": checkpoint_seed,
            }
            if algorithm == "PPO":
                model_kwargs.update(n_steps=2, batch_size=2)
            model = model_class("MlpPolicy", source_env, **model_kwargs)
            model.save(source_dir / "final_model")
            source_env.save(source_dir / "vec_normalize.pkl")
        finally:
            source_env.close()

    vec_envs: list[DummyVecEnv] = []

    def create_vec_env(env_fns, agent_cfg, normalize_obs):
        raw_env = DummyVecEnv([lambda: gym.make("Pendulum-v1")])
        vec_envs.append(raw_env)
        return VecNormalize(raw_env) if normalize_obs else raw_env

    def setup_without_learning(self, total_timesteps, callback, progress_bar, reset_num_timesteps, **kwargs):
        self._setup_learn(total_timesteps, callback, reset_num_timesteps=reset_num_timesteps)
        assert vec_envs[0].envs[0].np_random_seed == run_seed
        assert self.seed == run_seed
        assert self.action_space.np_random.random() == np.random.default_rng(run_seed).random()
        self.logger.record("test/run_destination", 1)
        self.logger.dump(step=2)
        self.logger.close()
        for item in callback:
            if isinstance(item, train_impl.SimpleCheckpointCallback):
                item.num_timesteps = 2
                item._on_step()
        return self

    monkeypatch.setattr(train_impl, "create_sb3_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(train_impl.Sb3VecEnvWrapper, "create_vec_env", create_vec_env)
    monkeypatch.setattr(model_class, "learn", setup_without_learning)
    args = configure_parser().parse_args(
        [
            artifact_task,
            "--algorithm",
            algorithm,
            "--headless",
            "--render-interval",
            "0",
            "--device",
            "cpu",
            "--save-freq",
            "2",
            "--hydra-override",
            "hydra.run.dir=selected",
            "--hydra-override",
            "hydra.job.chdir=true",
            "--hydra-override",
            f"agent.seed={run_seed}",
        ]
        + (["--checkpoint", str(Path("legacy/logs/sb3/old-run/final_model.zip"))] if resume else [])
    )
    try:
        train_impl.main(args)
    finally:
        for vec_env in vec_envs:
            vec_env.close()

    run = tmp_path / "selected"
    for filename in [
        "final_model.zip",
        "model_checkpoint_2_steps.zip",
        "vec_normalize.pkl",
        "vec_normalize_2_steps.pkl",
        "env.yaml",
        "agent.yaml",
        ".hydra/config.yaml",
    ]:
        assert (run / filename).is_file(), filename
    assert list((run / "tensorboard").rglob("events.out.tfevents.*"))
    assert not list(source_dir.rglob("events.out.tfevents.*"))
    assert yaml.safe_load((run / "env.yaml").read_text())["sim"]["render_interval"] == 0
    saved_agent = yaml.safe_load((run / "agent.yaml").read_text())
    assert isinstance(saved_agent, dict)
    assert saved_agent["device"] == "cpu"
    assert saved_agent["seed"] == run_seed
