import argparse
import json
import warnings
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import yaml
from stable_baselines3.common.vec_env import DummyVecEnv

from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import ParamDirection
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.ui.command_control_cfg import JoystickCommandControlCfg, KeyboardCommandControlCfg
from agxcave.agxenvs.ui.teleoperation import ThumbstickAxis
from agxcave.agxenvs.ui.teleoperation.joystick.triggers import Trigger
from agxcave.agxenvs.utils.parse_cfg import _resolve_entry_point
from agxcave.cli import train_impl
from agxcave.cli.hydra_cli_utils import build_hydra_argv
from agxcave.cli.play import play_lerobot_cli, play_sb3_impl
from agxcave.cli.play.play_cli import configure_parser
from agxcave.cli.play.play_sb3_impl import (
    _apply_play_hydra_overrides,
    _build_vec_normalized_env,
    _load_play_agent_cfg,
    _load_play_env_cfg,
    _print_command_bindings,
    _resolve_model_path,
)


@pytest.mark.parametrize(
    ("arguments", "command_device"),
    [
        (["agxcave/Task-v0", "run-001"], None),
        (["agxcave/Task-v0", "run-001", "--command-device", "keyboard"], "keyboard"),
        (["agxcave/Task-v0", "run-001", "--command-device", "joystick"], "joystick"),
    ],
)
def test_play_command_device_is_optional(arguments, command_device):
    args = configure_parser(argparse.ArgumentParser()).parse_args(["sb3", *arguments])

    assert args.command_device == command_device


@pytest.mark.parametrize(
    ("algorithm", "entry_point"), [("PPO", "sb3_ppo_cfg_entry_point"), ("SAC", "sb3_sac_cfg_entry_point")]
)
def test_play_uses_algorithm_specific_agent_config(monkeypatch, tmp_path, algorithm, entry_point):
    model_path = tmp_path / "model.zip"
    model_path.touch()
    registered_entry_points = []

    def register_task(_task, agent_entry_point):
        registered_entry_points.append(agent_entry_point)
        return lambda _function: lambda: None

    monkeypatch.setattr(play_sb3_impl, "build_hydra_argv", lambda _args: [])
    monkeypatch.setattr(play_sb3_impl, "hydra_task_config", register_task)

    play_sb3_impl.run(argparse.Namespace(task="agxcave/Task-v0", model_path=str(model_path), algorithm=algorithm))

    assert registered_entry_points == [entry_point]


@pytest.mark.parametrize("command_device", ["keyboard", "joystick"])
def test_missing_command_device_config_reports_task_and_device(monkeypatch, command_device):
    monkeypatch.setattr(play_sb3_impl, "load_cfg_from_registry", lambda _task, _key: SimpleNamespace())

    with pytest.raises(ValueError) as exc_info:
        play_sb3_impl._select_command_cfg("agxcave/Task-v0", command_device)

    assert str(exc_info.value) == f"Task 'agxcave/Task-v0' does not configure --command-device {command_device!r}."


@pytest.mark.parametrize(
    ("viewer_cfg", "expected_error"),
    [
        (None, "configured viewer"),
        (ViewerCfg(camera_mode="free"), "orbit camera"),
        (ViewerCfg(camera_mode="auto", origin_type="world"), "orbit camera"),
        (ViewerCfg(camera_mode="orbit"), None),
        (ViewerCfg(camera_mode="auto", origin_type="body", origin_name="robot"), None),
    ],
)
def test_joystick_camera_configuration_is_checked_before_environment_creation(
    monkeypatch, tmp_path, viewer_cfg, expected_error
):
    model_path = tmp_path / "final_model.zip"
    model_path.touch()
    command_cfg = JoystickCommandControlCfg(
        command_term_name="base_velocity",
        command_mappings={},
        camera_control=JoystickCommandControlCfg.CameraControlCfg(),
    )
    monkeypatch.setattr(play_sb3_impl, "_resolve_model_path", lambda _path: str(model_path))
    monkeypatch.setattr(play_sb3_impl, "_load_play_env_cfg", lambda _path, cfg, _task: cfg)
    monkeypatch.setattr(play_sb3_impl, "_load_play_agent_cfg", lambda *_args: {"normalize_obs": False})
    monkeypatch.setattr(
        play_sb3_impl,
        "load_cfg_from_registry",
        lambda _task, _key: SimpleNamespace(joystick_command_control=command_cfg),
    )
    monkeypatch.setattr(play_sb3_impl, "build_agx_args", lambda *_args, **_kwargs: [])

    class EnvironmentCreationReached(Exception):
        pass

    created = []

    def make_environment(*_args, **_kwargs):
        created.append(True)
        raise EnvironmentCreationReached

    monkeypatch.setattr(play_sb3_impl.gym, "make", make_environment)
    env_cfg = SimpleNamespace(
        sim=SimulationCfg(headless=False),
        scene=SimpleNamespace(viewer=viewer_cfg, scene_decorator=SimpleNamespace(font_size=0.0)),
        play_mode=lambda: None,
    )
    args_cli = SimpleNamespace(
        task="agxcave/Task-v0",
        command_device="joystick",
        model_path=str(model_path),
        headless=False,
        render_interval=None,
        video=False,
        hydra_overrides=[],
        agx_args=[],
        rcs=False,
    )

    if expected_error is None:
        with pytest.raises(EnvironmentCreationReached):
            play_sb3_impl._run_play(env_cfg, {"normalize_obs": False}, args_cli)
        assert created == [True]
    else:
        with pytest.raises(RuntimeError, match=expected_error):
            play_sb3_impl._run_play(env_cfg, {"normalize_obs": False}, args_cli)
        assert created == []


def test_joystick_play_reports_only_completed_episodes_after_early_exit(monkeypatch, tmp_path, capsys):
    """A user closing interactive play must not count a partial episode as completed."""
    model_path = tmp_path / "final_model.zip"
    model_path.touch()

    class ExitDuringFirstEpisodeEnv:
        def __init__(self):
            self.closed = False

        def reset(self):
            return object()

        def step(self, _action):
            raise play_sb3_impl.ExitException("closed by joystick")

        def close(self):
            self.closed = True

    env = ExitDuringFirstEpisodeEnv()
    command_cfg = JoystickCommandControlCfg(command_term_name="base_velocity", command_mappings={})
    command_device_cfg = SimpleNamespace(joystick_command_control=command_cfg)
    joystick_command_wrappers = []
    joystick_play_wrappers = []

    monkeypatch.setattr(play_sb3_impl, "build_agx_args", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(play_sb3_impl, "_resolve_model_path", lambda _path: str(model_path))
    monkeypatch.setattr(play_sb3_impl, "_load_play_env_cfg", lambda _path, cfg, _task: cfg)
    monkeypatch.setattr(play_sb3_impl, "_load_play_agent_cfg", lambda *_args: {"normalize_obs": False})
    monkeypatch.setattr(play_sb3_impl, "load_cfg_from_registry", lambda _task, _key: command_device_cfg)
    monkeypatch.setattr(play_sb3_impl.gym, "make", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        play_sb3_impl,
        "JoystickCommandControlWrapper",
        lambda wrapped, cfg: joystick_command_wrappers.append(cfg) or wrapped,
    )
    monkeypatch.setattr(play_sb3_impl, "EpisodeStatsWrapper", lambda wrapped, **kwargs: wrapped)
    monkeypatch.setattr(play_sb3_impl, "KeyBoardListenerWrapper", lambda wrapped: wrapped)
    monkeypatch.setattr(
        play_sb3_impl, "JoystickPlayControlWrapper", lambda wrapped, cfg: joystick_play_wrappers.append(cfg) or wrapped
    )
    monkeypatch.setattr(play_sb3_impl, "optional_realtime_wrapper", lambda wrapped, **_kwargs: wrapped)
    monkeypatch.setattr(play_sb3_impl, "realtime_from_args", lambda _args: False)
    monkeypatch.setattr(play_sb3_impl, "DummyVecEnv", lambda _env_fns: env)
    monkeypatch.setattr(play_sb3_impl.PPO, "load", lambda _path, **_kwargs: _FinishedPolicy())

    env_cfg = SimpleNamespace(
        sim=SimulationCfg(headless=False),
        scene=SimpleNamespace(scene_decorator=SimpleNamespace(font_size=0.0)),
        play_mode=lambda: None,
    )
    args_cli = SimpleNamespace(
        task="agxcave/Task-v0",
        command_device="joystick",
        agx_args=[],
        rcs=False,
        model_path=str(model_path),
        video=False,
        num_episodes=10,
        device="cpu",
        deterministic=True,
        hydra_overrides=[],
        headless=False,
        render_interval=None,
        realtime_factor=1.0,
    )

    play_sb3_impl._run_play(env_cfg, {"normalize_obs": False}, args_cli)

    output = capsys.readouterr().out
    assert joystick_command_wrappers == [command_cfg]
    assert joystick_play_wrappers == [command_cfg]
    assert "COMMAND-DEVICE PLAY RESULTS" in output
    assert "Episodes: 0" in output
    assert "Requested episodes: 10 (stopped early)" in output
    assert env.closed


def test_play_prints_agxrender_keyboard_playback_controls(capsys):
    from agxcave.agxtasks.locomotion.config.unitree_h1.command_play_cfg import CommandPlayCfg

    _print_command_bindings("keyboard", CommandPlayCfg().keyboard_command_control)

    output = capsys.readouterr().out
    assert "e=pause/resume, r=single-step while paused, n=reset episode" in output


def test_play_prints_joystick_axis_and_button_command_bindings(capsys):
    command_cfg = cast(
        JoystickCommandControlCfg,
        SimpleNamespace(
            command_mappings={
                "lin_vel_x": JoystickCommandControlCfg.CommandAxisMappingCfg(
                    index=0,
                    axis=ThumbstickAxis.L3_Y,
                    doc="forward",
                ),
                "lin_vel_y": JoystickCommandControlCfg.CommandTriggerMappingCfg(
                    index=1,
                    trigger_positive=Trigger.L2,
                    trigger_negative=Trigger.R2,
                    doc="lateral",
                ),
                "ang_vel_z": JoystickCommandControlCfg.CommandAxisMappingCfg(
                    index=2,
                    axis=ThumbstickAxis.L3_X,
                    doc="yaw",
                ),
            },
            camera_control=JoystickCommandControlCfg.CameraControlCfg(),
            joystick_naming_convention="Playstation 5",
        ),
    )

    _print_command_bindings("joystick", command_cfg)

    output = capsys.readouterr().out
    assert "lin_vel_x: L3-y" in output
    assert "lin_vel_y: L2/R2" in output
    assert "ang_vel_z: L3-x" in output
    assert "camera orbit: R3" in output
    assert "camera zoom: D-pad Up/Down" in output


def test_joystick_command_config_rejects_controls_with_conflicting_uses():
    """A command and the camera cannot silently compete for one physical axis."""
    with pytest.raises(ValueError, match="may only control one"):
        JoystickCommandControlCfg(
            command_term_name="base_velocity",
            command_mappings={
                "lin_vel_x": JoystickCommandControlCfg.CommandAxisMappingCfg(
                    index=0,
                    axis=ThumbstickAxis.R3_X,
                    doc="forward",
                )
            },
            camera_control=JoystickCommandControlCfg.CameraControlCfg(orbit_yaw_axis=ThumbstickAxis.R3_X),
        )


def test_lerobot_play_accepts_a_pretrained_model_path():
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        [
            "lerobot",
            "agxcave/Task-v0",
            "outputs/diffusion/example/pretrained_model",
            "--task-prompt",
            "lift cube",
            "--n-action-steps",
            "8",
            "--num-episodes",
            "2",
            "--video",
        ]
    )

    assert args.task == "agxcave/Task-v0"
    assert args.path == Path("outputs/diffusion/example/pretrained_model")
    assert args.task_prompt == "lift cube"
    assert args.n_action_steps == 8
    assert args.num_episodes == 2
    assert args.video
    assert args.device is None


def test_lerobot_play_requires_a_task():
    parser = configure_parser(argparse.ArgumentParser())

    with pytest.raises(SystemExit):
        parser.parse_args(["lerobot", "model/pretrained_model"])


def test_lerobot_play_accepts_a_model_path():
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        ["lerobot", "agxcave/Task-v0", "model/pretrained_model"]
    )

    assert args.path == Path("model/pretrained_model")


def test_lerobot_play_rejects_checkpoint_option():
    parser = configure_parser(argparse.ArgumentParser())

    with pytest.raises(SystemExit):
        parser.parse_args(["lerobot", "agxcave/Task-v0", "model/pretrained_model", "--checkpoint", "last"])


def test_lerobot_play_uses_a_direct_checkpoint_without_hydra(monkeypatch):
    from agxcave.cli.play import play_lerobot_impl as lerobot_playback

    args = configure_parser(argparse.ArgumentParser()).parse_args(
        ["lerobot", "agxcave/Task-v0", "model/pretrained_model"]
    )
    captured = {}

    def fake_run_play(play_args):
        captured["args"] = play_args

    monkeypatch.setattr(lerobot_playback, "run_play", fake_run_play)

    play_lerobot_cli.run(args)

    assert captured["args"] is args
    assert captured["args"].path == Path("model/pretrained_model")


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ([{"registry_name": "device_processor"}], {"device_processor": {"device": "cuda"}}),
        (
            [{"class": "lerobot.processor.device_processor.DeviceProcessorStep"}],
            {"DeviceProcessorStep": {"device": "cuda"}},
        ),
        (
            [
                {"registry_name": "device_processor"},
                {"class": "lerobot.processor.device_processor.DeviceProcessorStep"},
            ],
            {"device_processor": {"device": "cuda"}, "DeviceProcessorStep": {"device": "cuda"}},
        ),
        ([{"registry_name": "other", "class": "lerobot.processor.device_processor.DeviceProcessorStep"}], None),
        ([{"class": "plugin.DeviceProcessorStep"}], None),
        (None, None),
    ],
)
def test_lerobot_play_device_processor_overrides(tmp_path, steps, expected):
    import torch

    from agxcave.cli.play.play_lerobot_impl import _device_processor_overrides

    config_path = tmp_path / "processor.json"
    if steps is not None:
        config = {"steps": [{**step, "config": {"device": "cpu"}} for step in steps]}
        config_path.write_text(json.dumps(config), encoding="utf-8")

    assert _device_processor_overrides(config_path, torch.device("cuda")) == expected


def test_lerobot_play_discovers_plugins_before_loading_policy(monkeypatch, tmp_path):
    from agxcave.cli.play import play_lerobot_impl as lerobot_playback

    pretrained_path = tmp_path / "pretrained_model"
    _create_pretrained_model(pretrained_path)
    (pretrained_path / "config.json").write_text('{"type": "act_depth"}', encoding="utf-8")
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        ["lerobot", "agxcave/Task-v0", str(pretrained_path), "--device", "cpu", "--num-episodes", "1"]
    )
    args.agx_args = []  # The outer CLI supplies passthrough arguments after parsing.
    calls = []
    policy = SimpleNamespace(
        config=SimpleNamespace(input_features={}, output_features={}),
        reset=lambda: calls.append("policy reset"),
    )

    def get_policy_class(policy_type):
        calls.append(("policy type", policy_type))

        def from_pretrained(path, *, cli_overrides):
            calls.append(("checkpoint", path, cli_overrides))
            return policy

        return SimpleNamespace(from_pretrained=from_pretrained)

    def make_pre_post_processors(config, **kwargs):
        calls.append(("processors", config, kwargs["pretrained_path"]))
        return (lambda frame: frame), (lambda action: action)

    from agxcave.agxenvs.sim.simulation_context import ExitException

    def closed_viewer():
        raise ExitException("agxRender viewer session ended")

    robot = SimpleNamespace(
        connect=lambda: calls.append("connect"),
        disconnect=lambda: calls.append("disconnect"),
        get_observation=closed_viewer,
        last_terminated=False,
        last_truncated=False,
    )
    monkeypatch.setattr(lerobot_playback, "register_third_party_plugins", lambda: calls.append("discover plugins"))
    monkeypatch.setattr(lerobot_playback, "get_policy_class", get_policy_class)
    monkeypatch.setattr(lerobot_playback, "make_pre_post_processors", make_pre_post_processors)
    monkeypatch.setattr(lerobot_playback, "_CheckpointPlaybackEnvironment", lambda **kwargs: robot)

    play_lerobot_cli.run(args)

    assert calls == [
        "discover plugins",
        ("policy type", "act_depth"),
        ("checkpoint", pretrained_path, ["--device=cpu"]),
        ("processors", policy.config, str(pretrained_path)),
        "connect",
        "policy reset",
        "disconnect",
    ]


def _create_pretrained_model(path):
    path.mkdir(parents=True)
    (path / "config.json").touch()
    (path / "model.safetensors").touch()


def test_lerobot_play_resolves_a_model_directory(tmp_path):
    from agxcave.cli.play import play_lerobot_impl as lerobot_playback

    pretrained_path = tmp_path / "pretrained_model"
    _create_pretrained_model(pretrained_path)

    assert lerobot_playback._resolve_playback_pretrained_path(pretrained_path) == pretrained_path


def test_lerobot_play_requires_a_pretrained_model_directory(tmp_path):
    from agxcave.cli.play import play_lerobot_impl as lerobot_playback

    with pytest.raises(FileNotFoundError, match="Expected a LeRobot pretrained_model directory"):
        lerobot_playback._resolve_playback_pretrained_path(tmp_path / "unknown")


def test_lerobot_play_rejects_checkpoint_features_missing_from_task_environment():
    from agxcave.cli.play import play_lerobot_impl as lerobot_playback

    with pytest.raises(ValueError, match="does not provide checkpoint feature"):
        lerobot_playback._validate_checkpoint_features(
            {"observation.state": SimpleNamespace(shape=(2,))},
            {},
        )


def test_lerobot_play_rejects_incompatible_checkpoint_feature_shapes():
    from agxcave.cli.play import play_lerobot_impl as lerobot_playback

    with pytest.raises(ValueError, match="incompatible"):
        lerobot_playback._validate_checkpoint_features(
            {"observation.state": SimpleNamespace(shape=(2,))},
            {"observation.state": {"shape": (3,)}},
        )


@pytest.mark.parametrize(
    ("dataset_config", "expected"),
    [(None, 2000.0), ({}, 2000.0), ({"depth_output_unit": "mm"}, 2000.0), ({"depth_output_unit": "m"}, 2.0)],
)
@pytest.mark.parametrize("byte_depth", [False, True], ids=["float32", "uint8"])
def test_lerobot_play_uses_checkpoint_depth_unit(monkeypatch, tmp_path, dataset_config, expected, byte_depth):
    import torch

    from agxcave.cli.play import play_lerobot_impl as playback

    model = tmp_path / "pretrained_model"
    _create_pretrained_model(model)
    (model / "config.json").write_text('{"type": "act"}', encoding="utf-8")
    if dataset_config is not None:
        (model / "train_config.json").write_text(json.dumps({"dataset": dataset_config}), encoding="utf-8")

    key = "observation.images.depth"
    features = {
        key: {"dtype": "image", "shape": (1, 4, 8), "info": {"is_depth_map": True, "depth_unit": "mm"}},
        "action": {"dtype": "float32", "shape": (1,), "names": ["joint"]},
    }
    env = Mock()
    depth = torch.full((1, 1, 4, 8), 2, dtype=torch.uint8 if byte_depth else torch.float32)
    env.reset.return_value = ({"images": {"depth": depth}}, {})
    env.step.return_value = ({}, 0.0, True, False, {"extras": {}})
    policy = Mock()
    policy.config.input_features = {key: SimpleNamespace(shape=(1, 4, 8))}
    policy.config.output_features = {"action": SimpleNamespace(shape=(1,))}
    policy.select_action.return_value = torch.zeros(1, 1)
    monkeypatch.setattr(playback, "create_env", Mock(return_value=env))
    monkeypatch.setattr(playback, "get_features_from_env", lambda env: features)
    policy_class = Mock()
    policy_class.from_pretrained.return_value = policy
    monkeypatch.setattr(playback, "get_policy_class", lambda name: policy_class)
    monkeypatch.setattr(playback, "make_pre_post_processors", lambda *args, **kwargs: (lambda x: x, lambda x: x))
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        ["lerobot", "agxcave/Task-v0", str(model), "--device", "cpu", "--num-episodes", "1"]
    )
    args.agx_args = []
    playback.run_play(args)

    frame = policy.select_action.call_args.args[0]
    torch.testing.assert_close(frame[key], torch.full((1, 1, 4, 8), expected))
    env.close.assert_called_once()


@pytest.mark.parametrize("capture_video", [False, True])
def test_checkpoint_playback_environment_uses_task_feature_schema(monkeypatch, tmp_path, capture_video):
    from agxcave.cli.play import play_lerobot_impl as lerobot_playback

    class FakeApplication:
        def __init__(self):
            self.closed = False

    class FakeEnvironment:
        def __init__(self):
            self.actions = []
            self.closed = False
            self.app = FakeApplication()
            self.unwrapped = self

        def reset(self, *, seed):
            return {"state": "initial"}, {"seed": seed}

        def step(self, action):
            self.actions.append(action)
            return {"state": "next"}, 1.0, False, False, {"result": "running"}

        def close(self):
            self.closed = True

    environment = FakeEnvironment()
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["joint_0", "joint_1"]},
        "action": {"dtype": "float32", "shape": (2,), "names": ["joint_0", "joint_1"]},
    }
    create_env_calls = []

    def fake_create_env(*args, **kwargs):
        create_env_calls.append((args, kwargs))
        return environment

    monkeypatch.setattr(lerobot_playback, "create_env", fake_create_env)
    monkeypatch.setattr(lerobot_playback, "get_features_from_env", lambda env: features)
    monkeypatch.setattr(lerobot_playback, "prepare_obs_for_lerobot", lambda obs, schema: {"joint_0": obs["state"]})
    policy_features = {
        "observation.state": SimpleNamespace(shape=(2,)),
        "action": SimpleNamespace(shape=(2,)),
    }
    playback_environment = lerobot_playback._CheckpointPlaybackEnvironment(
        task="agxcave/Task-v0",
        pretrained_path=tmp_path,
        policy_features=policy_features,
        input_features=["observation.state"],
        output_features=["action"],
        seed=3,
        max_steps=None,
        agx_args=[],
        headless=True,
        render_interval=5,
        capture_video=capture_video,
        video_path="playback.webm" if capture_video else None,
    )

    playback_environment.connect()
    assert playback_environment.get_observation() == {"joint_0": "initial"}
    playback_environment.send_action(np.array([[0.25, -0.5]], dtype=np.float32))
    assert playback_environment.get_observation() == {"joint_0": "next"}
    playback_environment.disconnect()

    assert playback_environment.features == features
    assert create_env_calls == [
        (
            ("agxcave/Task-v0", "policy"),
            {
                "keep_only_max_steps": True,
                "max_steps": None,
                "headless": True,
                "render_interval": 5,
                "agx_args": ["--captureVideo", "1", "--videoName", "playback.webm"] if capture_video else [],
                "apply_play_mode": True,
            },
        )
    ]
    np.testing.assert_allclose(environment.actions[0], [0.25, -0.5])
    assert environment.closed


def test_lerobot_action_conversion_flattens_torch_actions():
    from agxcave.cli.play import play_lerobot_impl as lerobot_playback

    action = lerobot_playback._policy_action_to_array(lerobot_playback.torch.tensor([[1.0, 2.0]]))

    assert action.tolist() == [1.0, 2.0]


@pytest.mark.parametrize(
    ("arguments", "deterministic"),
    [
        (["agxcave/Task-v0", "run-001"], True),
        (["agxcave/Task-v0", "run-001", "--deterministic"], True),
        (["agxcave/Task-v0", "run-001", "--no-deterministic"], False),
    ],
)
def test_play_deterministic_option_can_be_enabled_or_disabled(arguments, deterministic):
    args = configure_parser(argparse.ArgumentParser()).parse_args(["sb3", *arguments])

    assert args.deterministic is deterministic


def test_play_accepts_hydra_configuration_selection():
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        ["sb3", "agxcave/Task-v0", "run-001", "--hydra-config", "conf/play"]
    )

    assert args.hydra_config == "conf/play"


@pytest.mark.parametrize(
    ("options", "headless", "render_interval"),
    [
        ([], False, None),
        (["--headless"], True, None),
        (["--headless", "--render-interval", "0"], True, 0),
        (["--render-interval", "4"], False, 4),
    ],
)
@pytest.mark.parametrize(
    ("source", "model_args"),
    [("sb3", ["run-001"]), ("lerobot", ["model/pretrained_model"])],
)
def test_play_accepts_rendering_options(source, model_args, options, headless, render_interval):
    args = configure_parser(argparse.ArgumentParser()).parse_args([source, "agxcave/Task-v0", *model_args, *options])

    assert args.headless is headless
    assert args.render_interval == render_interval


@pytest.mark.parametrize("interval", ["-1", "1.5", "invalid"])
@pytest.mark.parametrize(
    ("source", "model_args"),
    [("sb3", ["run-001"]), ("lerobot", ["model/pretrained_model"])],
)
def test_play_rejects_invalid_render_interval(source, model_args, interval):
    parser = configure_parser(argparse.ArgumentParser())
    with pytest.raises(SystemExit):
        parser.parse_args([source, "agxcave/Task-v0", *model_args, "--render-interval", interval])


def test_play_rejects_hydra_multirun():
    parser = configure_parser(argparse.ArgumentParser())

    with pytest.raises(SystemExit):
        parser.parse_args(["sb3", "agxcave/Task-v0", "run-001", "--hydra-multirun"])


def test_play_accepts_and_forwards_hydra_overrides():
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        [
            "sb3",
            "agxcave/Task-v0",
            "run-001",
            "--hydra-override",
            "env.sim.render_interval=4",
            "--hydra-override",
            "agent.normalize_obs=false",
        ]
    )

    assert build_hydra_argv(args) == ["env.sim.render_interval=4", "agent.normalize_obs=false"]


def test_franka_sb3_config_can_be_loaded_without_saferl():
    config = _resolve_entry_point("agxcave.agxtasks.manipulation.lift.config.franka.agents:sb3_ppo_cfg.yaml")

    assert config["experiment_name"] == "franka_lift"


def test_play_warns_when_vec_normalize_and_agent_config_differ(monkeypatch):
    vec_normalize = SimpleNamespace(norm_obs=True, norm_reward=True, training=True)
    agent_cfg = {"normalize_obs": True, "normalize_rewards": False}

    monkeypatch.setattr(
        "agxcave.cli.play.play_sb3_impl.VecNormalize.load",
        lambda _path, _env: vec_normalize,
    )

    with pytest.warns(RuntimeWarning, match="normalize_rewards is False in agent config but True in VecNormalize"):
        result = _build_vec_normalized_env(
            cast(DummyVecEnv, object()),
            "run/vec_normalize.pkl",
            agent_cfg,
        )

    assert result is vec_normalize
    assert not result.training


def test_play_does_not_warn_when_vec_normalize_matches_agent_config(monkeypatch):
    vec_normalize = SimpleNamespace(norm_obs=True, norm_reward=False, training=True)
    agent_cfg = {"normalize_obs": True, "normalize_rewards": False}

    monkeypatch.setattr(
        "agxcave.cli.play.play_sb3_impl.VecNormalize.load",
        lambda _path, _env: vec_normalize,
    )

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        _build_vec_normalized_env(
            cast(DummyVecEnv, object()),
            "run/vec_normalize.pkl",
            agent_cfg,
        )

    assert not caught_warnings


def test_play_reports_missing_model_path(tmp_path):
    missing_model_path = tmp_path / "missing-model.zip"

    with pytest.raises(FileNotFoundError, match="Model file not found"):
        _resolve_model_path(str(missing_model_path))


def test_play_loads_agent_config_saved_with_model(tmp_path, capsys):
    model_path = tmp_path / "final_model.zip"
    saved_agent_cfg = {"normalize_obs": True, "seed": 7}
    with open(tmp_path / "agent.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(saved_agent_cfg, handle)

    agent_cfg = _load_play_agent_cfg(str(model_path), {"normalize_obs": False}, "agxcave/Task-v0")

    assert agent_cfg == saved_agent_cfg
    assert f"Using agent config: {tmp_path / 'agent.yaml'}" in capsys.readouterr().out


def test_play_falls_back_to_registered_agent_config_without_saved_agent_config(tmp_path, capsys):
    registered_agent_cfg = {"normalize_obs": False}

    agent_cfg = _load_play_agent_cfg(str(tmp_path / "final_model.zip"), registered_agent_cfg, "agxcave/Task-v0")

    assert agent_cfg is registered_agent_cfg
    assert "Using registered task agent config for agxcave/Task-v0" in capsys.readouterr().out


class _RestorableEnvCfg:
    def __init__(self, marker="registered", headless=True):
        self.marker = marker
        self.sim = SimulationCfg(headless=headless)
        self.scene = SimpleNamespace(scene_decorator=SimpleNamespace(font_size=0.02))

    def play_mode(self):
        pass

    def from_dict(self, data):
        if "marker" in data:
            self.marker = data["marker"]
        if "sim" in data and "headless" in data["sim"]:
            self.sim.headless = data["sim"]["headless"]
        if "sim" in data and "render_interval" in data["sim"]:
            self.sim.render_interval = data["sim"]["render_interval"]


class _PathRestorableEnvCfg:
    def __init__(self):
        self.scene = SimpleNamespace(
            robot=SimpleNamespace(
                plx_cfg=SimpleNamespace(model_path=Path("registered.openplx")),
            )
        )
        self.loaded_model_path = None

    def from_dict(self, data):
        self.loaded_model_path = data["scene"]["robot"]["plx_cfg"]["model_path"]


def test_play_loads_environment_config_saved_with_model(tmp_path, capsys):
    model_path = tmp_path / "final_model.zip"
    saved_env_cfg = {"marker": "saved", "sim": {"headless": True}}
    with open(tmp_path / "env.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(saved_env_cfg, handle)
    env_cfg = _RestorableEnvCfg()

    restored_env_cfg = _load_play_env_cfg(str(model_path), env_cfg, "agxcave/Task-v0")

    assert restored_env_cfg is env_cfg
    assert env_cfg.marker == "saved"
    assert env_cfg.sim.headless
    assert f"Using environment config: {tmp_path / 'env.yaml'}" in capsys.readouterr().out


class _PlaybackMode(Enum):
    STOPPED = "stopped"
    RUNNING = "running"


class _EnumRestorableEnvCfg:
    def __init__(self):
        self.scene = SimpleNamespace(
            contact_material=SimpleNamespace(
                parameters=SimpleNamespace(
                    friction_coefficient=(0.4, ParamDirection.PRIMARY_DIRECTION),
                    friction_compliance=(
                        (1e-6, ParamDirection.PRIMARY_DIRECTION),
                        (6e-6, ParamDirection.SECONDARY_DIRECTION),
                    ),
                    playback_mode=_PlaybackMode.STOPPED,
                )
            )
        )
        self.parameters: dict[str, Any] | None = None

    def from_dict(self, data: dict[str, Any]) -> None:
        self.parameters = data["scene"]["contact_material"]["parameters"]


def test_play_rehydrates_all_enum_types_in_saved_environment_config(tmp_path):
    model_path = tmp_path / "final_model.zip"
    saved_env_cfg = {
        "scene": {
            "contact_material": {
                "parameters": {
                    "friction_coefficient": [
                        0.4,
                        {"_value_": 2, "_name_": "BOTH_PRIMARY_AND_SECONDARY", "_sort_order_": 2},
                    ],
                    "friction_compliance": [[1e-6, "PRIMARY_DIRECTION"], [6e-6, "SECONDARY_DIRECTION"]],
                    "playback_mode": "RUNNING",
                }
            }
        }
    }
    with open(tmp_path / "env.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(saved_env_cfg, handle)
    env_cfg = _EnumRestorableEnvCfg()

    _load_play_env_cfg(str(model_path), env_cfg, "agxcave/Task-v0")

    assert env_cfg.parameters is not None
    assert env_cfg.parameters["friction_coefficient"][1] is ParamDirection.BOTH_PRIMARY_AND_SECONDARY
    assert env_cfg.parameters["friction_compliance"][0][1] is ParamDirection.PRIMARY_DIRECTION
    assert env_cfg.parameters["friction_compliance"][1][1] is ParamDirection.SECONDARY_DIRECTION
    assert env_cfg.parameters["playback_mode"] is _PlaybackMode.RUNNING


@pytest.mark.parametrize("initial_texture", [None, Path("default.jpg")])
def test_play_restores_empty_texture_as_disabled(tmp_path, initial_texture):
    from agxcave.agxenvs.assets import BoxRigidBodyCfg
    from agxcave.agxenvs.utils.configclass import ConfigBase, configclass

    @configclass
    class TextureEnvCfg(ConfigBase):
        box: BoxRigidBodyCfg = BoxRigidBodyCfg(texture_file=initial_texture)

    (tmp_path / "env.yaml").write_text(yaml.safe_dump({"box": {"texture_file": ""}}))
    cfg = TextureEnvCfg()

    _load_play_env_cfg(str(tmp_path / "model.zip"), cfg, "agxcave/Task-v0")

    assert cfg.box.texture_file is None


def test_play_restores_path_values_in_saved_environment_config(tmp_path):
    model_path = tmp_path / "final_model.zip"
    saved_model_path = tmp_path / "PandaWithTool.openplx"
    with open(tmp_path / "env.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {"scene": {"robot": {"plx_cfg": {"model_path": str(saved_model_path)}}}},
            handle,
        )
    env_cfg = _PathRestorableEnvCfg()

    _load_play_env_cfg(str(model_path), env_cfg, "agxcave/Task-v0")

    assert env_cfg.loaded_model_path == saved_model_path
    assert isinstance(env_cfg.loaded_model_path, Path)


def test_play_resolves_packaged_asset_paths_in_saved_environment_config(tmp_path):
    model_path = tmp_path / "final_model.zip"
    saved_model_path = "agxcave://agxenvs/assets/Franka/Panda/Variants/PandaWithTool.openplx"
    with open(tmp_path / "env.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {"scene": {"robot": {"plx_cfg": {"model_path": saved_model_path}}}},
            handle,
        )
    env_cfg = _PathRestorableEnvCfg()

    _load_play_env_cfg(str(model_path), env_cfg, "agxcave/Task-v0")

    expected_path = (
        Path(play_sb3_impl.__file__).resolve().parents[2] / "agxenvs/assets/Franka/Panda/Variants/PandaWithTool.openplx"
    )
    assert env_cfg.loaded_model_path == expected_path
    assert isinstance(env_cfg.loaded_model_path, Path)


@pytest.mark.parametrize("packaged", [False, True])
def test_play_restores_mesh_paths_and_reapplies_overrides(tmp_path, packaged):
    from agxcave.agxenvs.assets import MeshRigidBodyCfg
    from agxcave.agxenvs.utils.configclass import ConfigBase, configclass

    @configclass
    class MeshEnvCfg(ConfigBase):
        stone: MeshRigidBodyCfg = MeshRigidBodyCfg(mesh_file=Path("default.obj"))

    mesh_path = (
        Path(play_sb3_impl.__file__).resolve().parents[2] / "agxenvs/assets/convex_stones/convex_rock2.obj"
        if packaged
        else tmp_path / "mesh.obj"
    )
    saved_cfg = MeshEnvCfg(stone=MeshRigidBodyCfg(mesh_file=mesh_path, visual_mesh_file=mesh_path))
    (tmp_path / "env.yaml").write_text(yaml.safe_dump(train_impl._yaml_safe_data(saved_cfg.to_dict())))
    cfg = MeshEnvCfg()

    _load_play_env_cfg(str(tmp_path / "model.zip"), cfg, "agxcave/Task-v0")

    assert cfg.stone.mesh_file == mesh_path
    assert cfg.stone.visual_mesh_file == mesh_path

    _apply_play_hydra_overrides(cfg, {}, ["env.stone.mesh_file=collision.obj", "env.stone.visual_mesh_file=visual.obj"])
    assert cfg.stone.mesh_file == Path("collision.obj")
    assert cfg.stone.visual_mesh_file == Path("visual.obj")


def test_play_falls_back_to_registered_environment_config_without_saved_env_config(tmp_path, capsys):
    env_cfg = _RestorableEnvCfg()

    restored_env_cfg = _load_play_env_cfg(str(tmp_path / "final_model.zip"), env_cfg, "agxcave/Task-v0")

    assert restored_env_cfg is env_cfg
    assert env_cfg.marker == "registered"
    assert "Using registered task environment config for agxcave/Task-v0" in capsys.readouterr().out


def test_play_hydra_overrides_take_precedence_over_saved_environment_config(tmp_path):
    model_path = tmp_path / "final_model.zip"
    with open(tmp_path / "env.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump({"marker": "saved", "sim": {"headless": True}}, handle)
    env_cfg = _RestorableEnvCfg()

    _load_play_env_cfg(str(model_path), env_cfg, "agxcave/Task-v0")
    _, agent_cfg = _apply_play_hydra_overrides(
        env_cfg,
        {"normalize_obs": True, "clip_obs": 10.0},
        ["env.sim.headless=false", "agent.normalize_obs=false", "agent.clip_reward=${.clip_obs}"],
    )

    assert env_cfg.marker == "saved"
    assert not env_cfg.sim.headless
    assert agent_cfg == {"normalize_obs": False, "clip_obs": 10.0, "clip_reward": 10.0}


def test_play_rejects_hydra_overrides_outside_supported_namespaces():
    with pytest.raises(ValueError, match="must target 'env.', 'agent.', or 'hydra.'"):
        _apply_play_hydra_overrides(
            _RestorableEnvCfg(),
            {"normalize_obs": False},
            ["other.value=1"],
        )


class _FinishedPlayEnv:
    def __init__(self):
        self.closed = False

    def reset(self):
        return object()

    def step(self, _action):
        return object(), 0.0, True, {}

    def close(self):
        self.closed = True


class _FinishedPolicy:
    def predict(self, _observation, deterministic):
        assert deterministic
        return object(), None


@pytest.mark.parametrize("normalize_obs", [True, False])
def test_play_loads_vec_normalize_only_when_configured(monkeypatch, tmp_path, normalize_obs):
    """Playback uses saved normalization statistics only when the agent requires them."""
    model_path = tmp_path / "final_model.zip"
    model_path.touch()
    env = _FinishedPlayEnv()
    loaded_vec_normalize_paths = []

    monkeypatch.setattr(play_sb3_impl, "build_agx_args", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(play_sb3_impl, "_resolve_model_path", lambda _path: str(model_path))
    monkeypatch.setattr(play_sb3_impl, "_load_play_agent_cfg", lambda *_args: {"normalize_obs": normalize_obs})
    monkeypatch.setattr(play_sb3_impl.gym, "make", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(play_sb3_impl, "EpisodeStatsWrapper", lambda wrapped_env, **kwargs: wrapped_env)
    monkeypatch.setattr(play_sb3_impl, "KeyBoardListenerWrapper", lambda wrapped_env: wrapped_env)
    monkeypatch.setattr(play_sb3_impl, "optional_realtime_wrapper", lambda wrapped_env, **_kwargs: wrapped_env)
    monkeypatch.setattr(play_sb3_impl, "realtime_from_args", lambda _args: False)
    monkeypatch.setattr(play_sb3_impl, "DummyVecEnv", lambda _env_fns: env)
    monkeypatch.setattr(play_sb3_impl.PPO, "load", lambda _path, **_kwargs: _FinishedPolicy())

    def build_vec_normalized_env(wrapped_env, path, _agent_cfg):
        assert wrapped_env is env
        loaded_vec_normalize_paths.append(path)
        return env

    monkeypatch.setattr(play_sb3_impl, "_build_vec_normalized_env", build_vec_normalized_env)
    if normalize_obs:
        expected_path = str(tmp_path / "vec_normalize.pkl")
        monkeypatch.setattr(play_sb3_impl, "_required_vec_normalize_path", lambda _path: expected_path)
    else:
        monkeypatch.setattr(
            play_sb3_impl,
            "_required_vec_normalize_path",
            lambda _path: pytest.fail("VecNormalize must not load when normalize_obs is false."),
        )

    env_cfg = SimpleNamespace(sim=SimulationCfg(headless=True), play_mode=lambda: None)
    args_cli = SimpleNamespace(
        task="agxcave/Task-v0",
        command_device=None,
        agx_args=[],
        rcs=False,
        model_path=str(model_path),
        video=False,
        num_episodes=1,
        device="cpu",
        deterministic=True,
        hydra_overrides=[],
        headless=False,
        render_interval=None,
        realtime_factor=1.0,
    )

    play_sb3_impl._run_play(env_cfg, {"normalize_obs": normalize_obs}, args_cli)

    assert loaded_vec_normalize_paths == ([str(tmp_path / "vec_normalize.pkl")] if normalize_obs else [])
    assert env.closed


@pytest.mark.parametrize(
    ("saved_render_interval", "options", "expected_render_interval", "expected_realtime"),
    [
        (0, [], 1, True),
        (4, [], 4, True),
        (0, ["--hydra-override", "env.sim.render_interval=4"], 4, True),
        (4, ["--hydra-override", "env.sim.render_interval=0"], 1, True),
        (0, ["--render-interval", "3"], 3, True),
        (4, ["--hydra-override", "env.sim.render_interval=8", "--render-interval", "2"], 2, True),
        (0, ["--headless"], 0, False),
        (4, ["--headless"], 4, False),
        (4, ["--headless", "--render-interval", "0"], 0, False),
        (0, ["--headless", "--render-interval", "3"], 3, False),
        (0, ["--headless", "--realtime", "1"], 0, True),
        (0, ["--headless", "--video"], 1, False),
        (0, ["--headless", "--video", "--render-interval", "3"], 3, False),
        (0, ["--video"], 1, True),
        (4, ["--command-device", "keyboard"], 4, True),
        (4, ["--command-device", "keyboard", "--render-interval", "3"], 3, True),
    ],
)
@pytest.mark.parametrize("saved_headless", [False, True])
def test_play_passes_saved_environment_config_to_gym_before_playback_overrides(
    monkeypatch,
    tmp_path,
    capsys,
    saved_render_interval,
    options,
    expected_render_interval,
    expected_realtime,
    saved_headless,
):
    model_path = tmp_path / "final_model.zip"
    model_path.touch()
    with open(tmp_path / "env.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {"marker": "saved", "sim": {"headless": saved_headless, "render_interval": saved_render_interval}}, handle
        )

    env = _FinishedPlayEnv()
    gym_make_calls = []
    keyboard_calls = []
    realtime_calls = []
    video_path = None
    monkeypatch.setattr(play_sb3_impl, "build_agx_args", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(play_sb3_impl, "_resolve_model_path", lambda _path: str(model_path))
    monkeypatch.setattr(play_sb3_impl, "_load_play_agent_cfg", lambda *_args: {"normalize_obs": False})

    close_env = env.close

    def close_and_finalize_capture():
        assert not env.closed
        assert "Video saved to:" not in capsys.readouterr().out
        close_env()
        if video_path is not None:
            video_path.write_bytes(b"finalized capture")

    monkeypatch.setattr(env, "close", close_and_finalize_capture)

    def make_env(_task, *, cfg, agx_args):
        nonlocal video_path
        assert cfg.marker == "saved"
        assert cfg.sim.headless is args_cli.headless
        assert cfg.sim.render_interval == expected_render_interval
        assert ("--captureVideo" in agx_args) is args_cli.video
        assert "--synchronize" not in agx_args
        gym_make_calls.append(cfg)
        if not args_cli.video:
            return env
        video_path = Path(agx_args[agx_args.index("--videoName") + 1])
        assert video_path.parent == tmp_path / "video"
        assert video_path.suffix == ".webm"
        capture_options = SimpleNamespace(captureVideo=True, videoName=str(video_path))
        app = SimpleNamespace(options=lambda: capture_options)
        return SimpleNamespace(get_wrapper_attr=lambda _name: app)

    monkeypatch.setattr(play_sb3_impl.gym, "make", make_env)
    monkeypatch.setattr(play_sb3_impl, "EpisodeStatsWrapper", lambda wrapped_env, **kwargs: wrapped_env)
    monkeypatch.setattr(
        play_sb3_impl, "KeyBoardListenerWrapper", lambda wrapped_env: keyboard_calls.append(True) or wrapped_env
    )
    monkeypatch.setattr(
        play_sb3_impl,
        "optional_realtime_wrapper",
        lambda wrapped_env, *, real_time, real_time_factor: realtime_calls.append(real_time) or wrapped_env,
    )
    monkeypatch.setattr(play_sb3_impl, "DummyVecEnv", lambda _env_fns: env)
    monkeypatch.setattr(play_sb3_impl.PPO, "load", lambda _path, **_kwargs: _FinishedPolicy())

    args_cli = configure_parser(argparse.ArgumentParser()).parse_args(
        ["sb3", "agxcave/Task-v0", str(model_path), "--num-episodes", "1", *options]
    )
    args_cli.agx_args = []
    env_cfg = _RestorableEnvCfg()
    command_cfg = KeyboardCommandControlCfg(command_term_name="base_velocity", command_mappings={}, reset_key="r")
    command_device_cfg = SimpleNamespace(keyboard_command_control=command_cfg, setup_viewer=lambda _env: None)
    monkeypatch.setattr(play_sb3_impl, "load_cfg_from_registry", lambda _task, _key: command_device_cfg)
    monkeypatch.setattr(play_sb3_impl, "KeyboardCommandControlWrapper", lambda wrapped_env, _cfg: wrapped_env)

    play_sb3_impl._run_play(env_cfg, {"normalize_obs": False}, args_cli)

    assert gym_make_calls == [env_cfg]
    assert env_cfg.marker == "saved"
    assert env_cfg.sim.headless is args_cli.headless
    assert env_cfg.sim.render_interval == expected_render_interval
    assert keyboard_calls == ([] if args_cli.headless else [True])
    assert realtime_calls == [expected_realtime]
    assert env.closed
    output = capsys.readouterr().out
    if video_path is not None:
        assert video_path.is_file()
        assert f"Video saved to: {video_path}" in output
    else:
        assert "Video saved to:" not in output


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--render-interval", "0"], "requires --headless"),
        (["--headless", "--video", "--render-interval", "0"], "cannot be combined with --video"),
        (["--headless", "--command-device", "keyboard"], "requires a visible window"),
    ],
)
def test_play_rejects_incompatible_rendering_options_before_creating_environment(
    monkeypatch, tmp_path, options, message
):
    model_path = tmp_path / "final_model.zip"
    model_path.touch()
    args = configure_parser(argparse.ArgumentParser()).parse_args(["sb3", "agxcave/Task-v0", str(model_path), *options])
    monkeypatch.setattr(
        play_sb3_impl.gym, "make", lambda *_args, **_kwargs: pytest.fail("Environment must not be created")
    )

    with pytest.raises(ValueError, match=message):
        play_sb3_impl._run_play(_RestorableEnvCfg(), {"normalize_obs": False}, args)


def test_training_saves_agent_and_environment_configs(tmp_path):
    env_cfg = SimpleNamespace(to_dict=lambda: {"sim": {"headless": True}})
    agent_cfg = {"normalize_obs": False, "seed": 7}

    train_impl._save_resolved_configs(str(tmp_path), env_cfg, agent_cfg)

    with open(tmp_path / "agent.yaml", encoding="utf-8") as handle:
        assert yaml.safe_load(handle) == agent_cfg
    with open(tmp_path / "env.yaml", encoding="utf-8") as handle:
        assert yaml.safe_load(handle) == {"sim": {"headless": True}}


def test_training_saves_packaged_asset_paths_portably(tmp_path):
    asset_path = (
        Path(train_impl.__file__).resolve().parents[1] / "agxenvs/assets/Franka/Panda/Variants/PandaWithTool.openplx"
    )
    env_cfg = SimpleNamespace(to_dict=lambda: {"scene": {"model_path": asset_path}})

    train_impl._save_resolved_configs(str(tmp_path), env_cfg, {})

    with open(tmp_path / "env.yaml", encoding="utf-8") as handle:
        env_yaml = yaml.safe_load(handle)
    assert env_yaml["scene"]["model_path"] == "agxcave://agxenvs/assets/Franka/Panda/Variants/PandaWithTool.openplx"


@pytest.mark.parametrize("structured_output", [False, True])
def test_lerobot_play_postprocesses_tensor_and_structured_outputs(monkeypatch, tmp_path, structured_output):
    import torch
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.processor import DeviceProcessorStep
    from lerobot.processor.factory import make_policy_processor_pipelines
    from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME

    from agxcave.cli.play import play_lerobot_impl as playback

    pretrained_path = tmp_path / "pretrained_model"
    _create_pretrained_model(pretrained_path)
    (pretrained_path / "config.json").write_text('{"type": "act"}', encoding="utf-8")
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        ["lerobot", "agxcave/Task-v0", str(pretrained_path), "--device", "cpu", "--num-episodes", "1"]
    )
    args.agx_args = []
    action = torch.tensor([[0.25, -0.5]])
    output = {"action": action, "prediction": {"future_state": torch.ones(1, 2)}} if structured_output else action
    policy = SimpleNamespace(
        config=ACTConfig(device="cpu"),
        reset=lambda: None,
        select_action=lambda frame: output,
    )
    preprocessor, postprocessor = make_policy_processor_pipelines([DeviceProcessorStep(device="cpu")], [])
    preprocessor.save_pretrained(pretrained_path, config_filename=f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json")
    postprocessor.save_pretrained(pretrained_path, config_filename=f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json")
    sent_actions = []
    lifecycle = []
    robot = SimpleNamespace(
        features={},
        connect=lambda: lifecycle.append("connect"),
        disconnect=lambda: lifecycle.append("disconnect"),
        viewer_has_closed=lambda: False,
        get_observation=lambda: {},
        last_terminated=False,
        last_truncated=False,
        last_reward=1.0,
        info={"extras": {}},
    )

    def send_action(value):
        sent_actions.append(value)
        robot.last_terminated = True

    robot.send_action = send_action
    monkeypatch.setattr(
        playback, "get_policy_class", lambda policy_type: SimpleNamespace(from_pretrained=lambda *a, **kw: policy)
    )
    monkeypatch.setattr(playback, "build_inference_frame", lambda **kw: {})
    monkeypatch.setattr(playback, "_CheckpointPlaybackEnvironment", lambda **kw: robot)

    playback.run_play(args)

    assert lifecycle == ["connect", "disconnect"]
    assert len(sent_actions) == 1
    torch.testing.assert_close(sent_actions[0], action)
