"""Task profiles at real configuration-loading and playback construction boundaries."""

import argparse
import runpy
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import gymnasium as gym
import numpy as np
import pytest
import yaml
from gymnasium.envs.registration import EnvSpec
from hydra.core.config_store import ConfigStore
from stable_baselines3.common.base_class import BaseAlgorithm

import agxcave.agxtasks  # noqa: F401 - task registration
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.manager_based_env_cfg import TerminationsCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.mdp import time_out
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.terrains.terrain_model_cfg import RigidTerrainCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxrl.lerobot import environment as lerobot_environment
from agxcave.agxrl.sb3.callbacks import VideoEvalCallback
from agxcave.cli.play import play_sb3_impl
from agxcave.cli.play.play_cli import configure_parser


TASK = "PlayModeContractTest-v0"


@configclass
class PlaybackSceneCfg(InteractiveSceneCfg):
    terrain: RigidTerrainCfg = RigidTerrainCfg(num_elements_x=201, num_elements_y=201, element_size=0.2)


@configclass
class PlaybackEnvCfg(ManagerBasedEnvCfg):
    """Synthetic task profile; no built-in task settings are chosen by these tests."""

    decimation: int = 1
    scene: PlaybackSceneCfg = PlaybackSceneCfg()
    actions: object = {}
    observations: object = {}
    rewards: object = {}
    terminations: TerminationsCfg = TerminationsCfg(
        max_steps=TerminationTermCfg(func=time_out, time_out=True, params={"limit": 10})
    )
    marker: str = "registered"
    observed_marker: str = ""
    profile_calls: int = 0
    seed: int = 0
    profile_settings: dict[str, int] = {"difficulty": 0}

    def __post_init__(self):
        self.sim.dt = 0.02

    def play_mode(self) -> None:
        super().play_mode()
        self.observed_marker = self.marker
        self.marker = "playback"
        self.seed = 99
        self.profile_settings["difficulty"] = 99
        self.scene.terrain.num_elements_x = 51
        self.scene.terrain.num_elements_y = 51
        self.sim.headless = False
        self.sim.render_interval = 7
        self.terminations.max_steps.params["limit"] = 20
        self.profile_calls += 1


@pytest.fixture
def registered_task(monkeypatch):
    monkeypatch.setitem(
        gym.registry,
        TASK,
        EnvSpec(
            id=TASK,
            entry_point="agxcave.agxenvs:ManagerBasedEnv",
            kwargs={"env_cfg_entry_point": f"{__name__}:PlaybackEnvCfg"},
        ),
    )
    return TASK


class EnvironmentReached(Exception):
    """Stop playback at construction, without loading a policy or simulator."""


def test_general_config_loading_does_not_apply_play_mode(registered_task):
    first = parse_env_cfg(registered_task)
    assert isinstance(first, PlaybackEnvCfg)
    first.play_mode()
    assert first.scene.terrain.num_elements_x == first.scene.terrain.num_elements_y == 51
    second = parse_env_cfg(registered_task)
    assert isinstance(second, PlaybackEnvCfg)
    assert second.marker == "registered"
    assert second.profile_calls == 0
    assert second.seed == 0
    assert second.terminations.max_steps.params["limit"] == 10
    assert second.scene.terrain.num_elements_x == second.scene.terrain.num_elements_y == 201


def test_hydra_keeps_task_subclass_without_implicitly_applying_profile(registered_task, tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test",
            "env.marker=hydra",
            "env.scene.terrain.num_elements_x=301",
            f"hydra.run.dir={tmp_path}",
            "hydra.output_subdir=null",
            "hydra.job.chdir=false",
        ],
    )
    received = []

    @hydra_task_config(registered_task, "")
    def run(cfg, agent_cfg):
        assert isinstance(cfg, PlaybackEnvCfg)
        assert cfg.marker == "hydra"
        assert cfg.profile_calls == 0
        assert cfg.scene.terrain.num_elements_x == 301
        cfg.play_mode()
        assert cfg.scene.terrain.num_elements_x == 51
        received.append(cfg)

    try:
        run()
    finally:
        ConfigStore.instance().repo.pop(f"{registered_task}.yaml", None)

    assert len(received) == 1
    assert received[0].observed_marker == "hydra"
    assert received[0].profile_calls == 1


@pytest.mark.parametrize("saved_config", [False, True])
@pytest.mark.parametrize("explicit_overrides", [False, True])
@pytest.mark.parametrize("algorithm", ["PPO", "SAC"])
def test_sb3_loads_task_profile_before_explicit_overrides(
    registered_task, tmp_path, monkeypatch, saved_config, explicit_overrides, algorithm
):
    model_path = tmp_path / "model.zip"
    model_path.touch()
    if saved_config:
        (tmp_path / "env.yaml").write_text(
            yaml.safe_dump(
                {
                    "marker": "saved",
                    "sim": {"dt": 0.031},
                    "seed": 7,
                    "scene": {"terrain": {"num_elements_x": 401, "element_size": 0.3}},
                }
            ),
            encoding="utf-8",
        )
    cfg = parse_env_cfg(registered_task)
    arguments = [
        "sb3",
        registered_task,
        str(model_path),
        "--algorithm",
        algorithm,
        "--headless",
        "--render-interval",
        "2",
    ]
    if explicit_overrides:
        arguments += [
            "--hydra-override",
            "env.marker=user",
            "--hydra-override",
            "env.seed=11",
            "--hydra-override",
            "env.sim.render_interval=4",
            "--hydra-override",
            "env.scene.terrain.num_elements_x=101",
        ]
    args = configure_parser(argparse.ArgumentParser()).parse_args(arguments)
    args.agx_args = []
    captured = []

    def make_env(task, *, cfg, agx_args):
        captured.append(cfg)
        raise EnvironmentReached

    monkeypatch.setattr(play_sb3_impl.gym, "make", make_env)
    with pytest.raises(EnvironmentReached):
        play_sb3_impl._run_play(cfg, {"normalize_obs": False}, args)

    assert captured == [cfg]
    assert isinstance(cfg, PlaybackEnvCfg)
    assert cfg.profile_calls == 1
    assert cfg.observed_marker == ("saved" if saved_config else "registered")
    assert cfg.marker == ("user" if explicit_overrides else "playback")
    assert cfg.seed == (11 if explicit_overrides else 99)
    assert cfg.sim.dt == (0.031 if saved_config else 0.02)
    assert cfg.sim.headless is True
    assert cfg.sim.render_interval == 2
    assert cfg.scene.terrain.num_elements_x == (101 if explicit_overrides else 51)
    assert cfg.scene.terrain.num_elements_y == 51
    assert cfg.scene.terrain.element_size == (0.3 if saved_config else 0.2)


@pytest.mark.parametrize("control", ["random", "policy"])
@pytest.mark.parametrize("apply_play_mode", [False, True])
def test_lerobot_only_applies_profile_when_explicitly_requested(registered_task, monkeypatch, control, apply_play_mode):
    captured = []

    def make_env(task, *, cfg, agx_args):
        captured.append(cfg)
        raise EnvironmentReached

    monkeypatch.setattr(lerobot_environment.gym, "make", make_env)
    with pytest.raises(EnvironmentReached):
        lerobot_environment.create_env(
            registered_task, control, headless=True, render_interval=0, max_steps=3, apply_play_mode=apply_play_mode
        )

    cfg = captured[0]
    assert isinstance(cfg, PlaybackEnvCfg)
    assert cfg.profile_calls == int(apply_play_mode)
    assert cfg.marker == ("playback" if apply_play_mode else "registered")
    assert cfg.sim.headless is True
    assert cfg.sim.render_interval == 0
    assert cfg.terminations.max_steps.params["limit"] == 3
    expected_size = 51 if apply_play_mode else 201
    assert cfg.scene.terrain.num_elements_x == cfg.scene.terrain.num_elements_y == expected_size


class OneStepEnv(gym.Env):
    """Exercise SB3's vector environment without allocating an AGX simulation."""

    def __init__(self):
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(1, dtype=np.float32), 0.0, True, False, {}


@pytest.mark.parametrize("record_video", [False, True])
def test_video_evaluation_uses_independent_run_config(registered_task, tmp_path, monkeypatch, record_video):
    from agxcave.agxrl.sb3 import wrappers

    cfg = parse_env_cfg(registered_task)
    assert isinstance(cfg, PlaybackEnvCfg)
    cfg.marker = "run override"
    cfg.sim.dt = 0.037
    cfg.sim.headless = True
    cfg.sim.render_interval = 0
    cfg.scene.terrain.element_size = 0.4
    captured = []

    def make_env(task, *, cfg, **kwargs):
        captured.append(cfg)
        assert cfg.profile_calls == 1
        assert cfg.observed_marker == "run override"
        return OneStepEnv()

    monkeypatch.setattr(gym, "make", make_env)
    monkeypatch.setattr(wrappers, "EpisodeStatsWrapper", lambda env, **kwargs: env)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=1))
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    callback = VideoEvalCallback(registered_task, cfg, eval_freq=1, save_path=str(tmp_path), verbose=0)
    callback.model = cast(
        BaseAlgorithm,
        SimpleNamespace(
            get_vec_normalize_env=lambda: None,
            predict=lambda obs, **kwargs: (np.zeros((1, 1), dtype=np.float32), None),
        ),
    )

    if record_video:
        callback._evaluate_and_record()
        callback._evaluate_and_record()
        assert len(captured) == 2
        assert captured[0] is not captured[1]
    else:
        try:
            callback._create_eval_env()
            callback._create_eval_env()
            assert len(captured) == 1
        finally:
            if callback.eval_env is not None:
                callback.eval_env.close()

    for evaluation_cfg in captured:
        assert evaluation_cfg is not cfg
        assert evaluation_cfg.sim is not cfg.sim
        assert evaluation_cfg.sim.dt == 0.037
        assert evaluation_cfg.sim.headless is False
        assert evaluation_cfg.sim.render_interval == 7
        assert evaluation_cfg.scene.terrain is not cfg.scene.terrain
        assert evaluation_cfg.scene.terrain.num_elements_x == evaluation_cfg.scene.terrain.num_elements_y == 51
        assert evaluation_cfg.scene.terrain.element_size == 0.4
    assert cfg.marker == "run override"
    assert cfg.profile_calls == 0
    assert cfg.sim.dt == 0.037
    assert cfg.sim.headless is True
    assert cfg.sim.render_interval == 0
    assert cfg.scene.terrain.num_elements_x == cfg.scene.terrain.num_elements_y == 201
    assert cfg.scene.terrain.element_size == 0.4


@pytest.mark.parametrize(
    "env_overrides",
    [
        ["env.seed=11", "env.profile_settings.difficulty=11"],
        ["env.seed=11", "+env.profile_settings={difficulty:11}"],
        ["++env.seed=11", "++env.profile_settings.difficulty=11"],
    ],
    ids=["replace", "add", "force-add"],
)
def test_saferl_applies_profile_before_hydra_and_cli_overrides(registered_task, tmp_path, monkeypatch, env_overrides):
    pytest.importorskip("safe_rl")
    from agxcave.agxrl.saferl import vecenv_wrapper

    model = tmp_path / "model_1.pt"
    model.touch()
    script = Path(__file__).resolve().parents[1] / "scripts/reinforcement_learning/saferl/play.py"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--task",
            registered_task,
            "--load-run",
            str(tmp_path),
            "--headless",
            "env.marker=user",
            "env.scene.terrain.num_elements_x=101",
            *env_overrides,
            f"hydra.run.dir={tmp_path / 'hydra'}",
            "hydra.output_subdir=null",
            "hydra.job.chdir=false",
        ],
    )
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    captured = []

    def make_env(env_fns, *, cfg, **kwargs):
        captured.append(cfg)
        raise EnvironmentReached

    monkeypatch.setattr(vecenv_wrapper, "SubprocSafeRlWrapper", make_env)
    namespace = runpy.run_path(str(script))
    try:
        with pytest.raises(EnvironmentReached):
            namespace["main"]()
    finally:
        ConfigStore.instance().repo.pop(f"{registered_task}.yaml", None)

    assert len(captured) == 1
    cfg = captured[0]
    assert isinstance(cfg, PlaybackEnvCfg)
    assert cfg.profile_calls == 1
    assert cfg.marker == "user"
    assert cfg.seed == 11
    assert cfg.profile_settings["difficulty"] == 11
    assert cfg.sim.headless is True
    assert cfg.scene.terrain.num_elements_x == 101
    assert cfg.scene.terrain.num_elements_y == 51


def test_sb3_loads_height_scanner_anchor(tmp_path):
    from agxcave.agxtasks.locomotion.config.unitree_h1.locomotion_cfg import LocomotionEnvCfg

    (tmp_path / "env.yaml").write_text(
        yaml.safe_dump(
            {
                "scene": {
                    "terrain_height_scanner": {
                        "anchor": {
                            "source_type": "observer",
                            "source_name": "custom_mount",
                            "sensor_offset": [0.2, 0.3, 0.4],
                            "sensor_rotation": [0.2, [0, 0, 1]],
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    cfg = play_sb3_impl._load_play_env_cfg(
        str(tmp_path / "model.zip"), LocomotionEnvCfg(), "agxcave/UnitreeH1-Locomotion-v0"
    )

    anchor = cfg.scene.terrain_height_scanner.anchor
    assert anchor.source_type == "observer"
    assert anchor.source_name == "custom_mount"
    assert anchor.sensor_offset == (0.2, 0.3, 0.4)
    angle, axis = anchor.sensor_rotation
    assert angle == 0.2
    assert tuple(axis) == (0, 0, 1)


@pytest.mark.parametrize("saved_config", [False, True])
def test_standalone_sb3_applies_h1_profile_after_saved_config_before_hydra_overrides(
    tmp_path, monkeypatch, saved_config
):
    from agxcave.agxtasks.locomotion.config.unitree_h1.locomotion_cfg import LocomotionEnvCfg

    task = "agxcave/UnitreeH1-Locomotion-v0"
    (tmp_path / "final_model.zip").touch()
    if saved_config:
        (tmp_path / "env.yaml").write_text(
            yaml.safe_dump(
                {
                    "sim": {"dt": 0.003, "headless": True, "render_interval": 0},
                    "commands": {"base_velocity": {"curriculum": True, "ranges": {"lin_vel_x": [-0.1, 0.1]}}},
                    "curriculums": {"vel_prog": {"params": {"initial_cycle_time": 0.63}}},
                }
            ),
            encoding="utf-8",
        )
    script = Path(__file__).resolve().parents[1] / "scripts/reinforcement_learning/sb3/play.py"
    overrides = ["++env.curriculums.vel_prog.params.initial_cycle_time=0.6"] if saved_config else []
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--task",
            task,
            "--load-run",
            str(tmp_path),
            *overrides,
            "env.scene.terrain.num_elements_x=101",
            f"hydra.run.dir={tmp_path / 'hydra'}",
            "hydra.output_subdir=null",
            "hydra.job.chdir=false",
        ],
    )
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    captured = []

    def make_env(task, *, cfg, **kwargs):
        captured.append(cfg)
        raise EnvironmentReached

    monkeypatch.setattr(gym, "make", make_env)
    namespace = runpy.run_path(str(script))
    try:
        with pytest.raises(EnvironmentReached):
            namespace["main"]()
    finally:
        ConfigStore.instance().repo.get("agxcave", {}).pop("UnitreeH1-Locomotion-v0.yaml", None)

    assert len(captured) == 1
    cfg = captured[0]
    assert isinstance(cfg, LocomotionEnvCfg)
    assert cfg.commands.base_velocity.curriculum is False
    assert cfg.commands.base_velocity.ranges.lin_vel_x == (-1.0, 2.0)
    assert cfg.curriculums.vel_prog.params["initial_cycle_time"] == (0.6 if saved_config else 0.54872)
    assert cfg.scene.terrain.num_elements_x == 101
    assert cfg.sim.dt == (0.003 if saved_config else 0.002)
    assert cfg.sim.headless is False
    assert cfg.sim.render_interval >= 1
