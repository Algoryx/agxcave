import argparse
import json
import logging
import threading
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.robots.utils import make_robot_from_config

from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobot, AgxCaveRobotConfig
from agxcave.agxrl.lerobot.async_inference import AgxCaveRobotClient
from agxcave.cli.lerobot_options import add_play_options
from agxcave.cli.play_async import play_lerobot_async_impl as play_lerobot_async
from agxcave.cli.play_async.play_async_cli import add_client_options, configure_parser


def test_lerobot_factory_discovers_agxcave_robot():
    config = AgxCaveRobotConfig(
        task="agxcave/Wara-Challenge-Task-Space-v0",
        policy_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(14,)),
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
        },
    )

    robot = make_robot_from_config(config)

    assert isinstance(robot, AgxCaveRobot)
    assert robot.config is config
    assert not robot.is_connected


def test_async_playback_parser_shares_checkpoint_options():
    sync_parser = argparse.ArgumentParser()
    add_play_options(sync_parser)
    async_parser = argparse.ArgumentParser()
    add_client_options(async_parser)
    argv = [
        "agxcave/task",
        "checkpoint/pretrained_model",
        "--device",
        "cpu",
        "--n-action-steps",
        "8",
        "--num-episodes",
        "2",
        "--headless",
        "--video",
        "--render-interval",
        "2",
        "--rcs",
        "--seed",
        "42",
        "--max-steps",
        "100",
        "--task-prompt",
        "lift cube",
    ]
    sync_args = vars(sync_parser.parse_args(argv))
    async_args = vars(async_parser.parse_args(argv))
    assert {key: async_args[key] for key in sync_args} == sync_args
    assert async_args["path"] == Path("checkpoint/pretrained_model")
    defaults = async_parser.parse_args(["task", "model"])
    assert defaults.n_action_steps == 16
    assert defaults.device is None
    aliases = async_parser.parse_args(["task", "model", "--policy-device", "cuda", "--actions-per-chunk", "4"])
    assert aliases.device == "cuda"
    assert aliases.n_action_steps == 4
    with pytest.raises(SystemExit):
        async_parser.parse_args(["task", "model", "--run-dir", "run"])


def test_async_playback_loads_checkpoint_without_dataset_or_hydra(tmp_path, monkeypatch):
    model_path = tmp_path / "pretrained_model"
    model_path.mkdir()
    (model_path / "model.safetensors").touch()
    (model_path / "config.json").write_text(
        json.dumps(
            {
                "type": "gr00t",
                "input_features": {"observation.state": {"type": "STATE", "shape": [2]}},
                "output_features": {"action": {"type": "ACTION", "shape": [1]}},
            }
        )
    )
    client = Mock()
    client.robot.features = {"action": {"names": ["joint"], "shape": (1,)}}
    client.robot.env.unwrapped.step_dt = 0.02
    client.start.return_value = False
    factory = Mock(return_value=client)
    monkeypatch.setattr(play_lerobot_async, "AgxCaveRobotClient", factory)
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        [
            "lerobot",
            "client",
            "agxcave/task",
            str(model_path),
            "--device",
            "cpu",
            "--num-episodes",
            "2",
            "--headless",
            "--render-interval",
            "0",
            "--rcs",
        ]
    )
    args.agx_args = ["--window", "800", "600"]
    with pytest.raises(RuntimeError, match="Failed to connect"):
        args.func(args)
    cfg = factory.call_args.args[0]
    assert cfg.policy_type == "groot"
    assert cfg.robot.dataset_id is None
    assert cfg.robot.apply_play_mode is True
    assert cfg.robot.input_features == ["observation.state"]
    assert cfg.robot.output_features == ["action"]
    assert cfg.robot.policy_features["action"].shape == (1,)
    assert cfg.robot.headless and cfg.robot.render_interval == 0
    assert "--rcs" in cfg.robot.agx_args and "--window" in cfg.robot.agx_args
    assert cfg.fps == 50
    assert factory.call_args.kwargs == {"num_episodes": 2}
    client.stop.assert_called_once()


def test_checkpoint_robot_uses_environment_feature_names_without_metadata():
    robot = AgxCaveRobot(
        AgxCaveRobotConfig(
            task="task",
            input_features=["observation.state"],
            output_features=["action"],
            policy_features={
                "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
                "action": PolicyFeature(type=FeatureType.ACTION, shape=(1,)),
            },
        )
    )
    features = {
        "observation.state": {"shape": (2,), "names": ["joint_0", "joint_1"]},
        "action": {"shape": (1,), "names": ["motor"]},
        "observation.unused": {"shape": (1,), "names": ["unused"]},
    }
    robot._configure_features(features)
    assert robot.meta is None
    assert set(robot.features) == {"observation.state", "action"}
    assert robot.action_features == {"motor": float}
    with pytest.raises(ValueError, match="incompatible"):
        robot._configure_features({**features, "action": {"shape": (2,), "names": ["a", "b"]}})
    with pytest.raises(ValueError, match="Unknown LeRobot"):
        robot._configure_features({"action": features["action"]})


@pytest.mark.parametrize("episode_index, resets, stopped", [(1, [11], False), (2, [], True)])
def test_async_client_honors_episode_limit(monkeypatch, episode_index, resets, stopped):
    from lerobot.async_inference.robot_client import RobotClient

    seeds = []
    client = object.__new__(AgxCaveRobotClient)
    client.num_episodes = 2
    client.robot = cast(
        AgxCaveRobot,
        SimpleNamespace(
            episode_index=episode_index,
            last_terminated=True,
            last_truncated=False,
            config=SimpleNamespace(seed=10),
            reset=lambda seed: seeds.append(seed),
        ),
    )

    client.shutdown_event = threading.Event()
    client.action_queue_lock = threading.Lock()
    client.latest_action_lock = threading.Lock()
    client.action_queue = Queue()
    client.must_go = threading.Event()
    client.logger = logging.getLogger(__name__)
    monkeypatch.setattr(RobotClient, "control_loop_action", lambda self, verbose: {})
    client.control_loop_action()
    assert seeds == resets
    assert client.shutdown_event.is_set() == stopped


@pytest.mark.parametrize("compatible", [True, False])
@pytest.mark.parametrize("apply_play_mode", [False, True])
def test_checkpoint_robot_connect_forwards_rendering_and_closes_on_feature_error(
    monkeypatch, compatible, apply_play_mode
):
    from agxcave.agxrl.lerobot import agxcave_robot

    robot = AgxCaveRobot(
        AgxCaveRobotConfig(
            task="task",
            seed=7,
            max_steps=20,
            headless=True,
            render_interval=2,
            apply_play_mode=apply_play_mode,
            agx_args=["--rcs"],
            capture_eval_video=True,
            captured_eval_video_path="test.mp4",
            input_features=["observation.state"],
            output_features=["action"],
            policy_features={
                "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
                "action": PolicyFeature(type=FeatureType.ACTION, shape=(1,)),
            },
        )
    )
    env = Mock()
    env.reset.return_value = ({}, {})
    create_env = Mock(return_value=env)
    monkeypatch.setattr(agxcave_robot, "create_env", create_env)
    monkeypatch.setattr(
        agxcave_robot,
        "get_features_from_env",
        lambda env: {
            "observation.state": {"shape": (2 if compatible else 3,), "names": ["joint_0", "joint_1"]},
            "action": {"shape": (1,), "names": ["motor"]},
        },
    )
    if not compatible:
        with pytest.raises(ValueError, match="incompatible"):
            robot.connect()
        env.close.assert_called_once()
        assert not robot.is_connected
        return
    try:
        robot.connect()
        create_env.assert_called_once_with(
            "task",
            "policy",
            keep_only_max_steps=True,
            max_steps=20,
            agx_args=["--rcs"],
            headless=True,
            render_interval=2,
            apply_play_mode=apply_play_mode,
        )
        env.reset.assert_called_once_with(seed=7)
        capture = env.unwrapped.app.getVideoServerCapture.return_value
        capture.setFilename.assert_called_once_with("test.mp4")
        capture.startCapture.assert_called_once()
        from agxcave.agxenvs.sim.simulation_context import ExitException

        env.step.side_effect = ExitException("agxRender viewer session ended")
        with pytest.raises(ExitException, match="viewer session ended"):
            robot.send_action({"motor": 0.0})
    finally:
        robot.disconnect()
    capture.stopProcess.assert_called_once()
    env.close.assert_called_once()


def test_async_client_stops_when_viewer_closes(monkeypatch, tmp_path):
    from agxcave.agxenvs.sim.simulation_context import ExitException

    model_path = tmp_path / "pretrained_model"
    model_path.mkdir()
    (model_path / "model.safetensors").touch()
    (model_path / "config.json").write_text(json.dumps({"type": "act", "input_features": {}, "output_features": {}}))
    client = Mock()
    client.robot.env.unwrapped.step_dt = 0.02
    client.control_loop.side_effect = ExitException("agxRender viewer session ended")
    monkeypatch.setattr(play_lerobot_async, "AgxCaveRobotClient", Mock(return_value=client))
    receiver_thread = Mock()
    monkeypatch.setattr(play_lerobot_async.threading, "Thread", Mock(return_value=receiver_thread))
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        ["lerobot", "client", "agxcave/task", str(model_path), "--device", "cpu"]
    )
    args.agx_args = []

    args.func(args)

    client.control_loop.assert_called_once_with(task="")
    client.stop.assert_called_once_with()
    receiver_thread.start.assert_called_once_with()
    receiver_thread.join.assert_called_once_with(timeout=2)
