import argparse
import json
from pathlib import Path
from unittest.mock import Mock
from typing import cast

import pytest
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.robots.utils import make_robot_from_config

from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobot, AgxCaveRobotConfig
from lerobot.inference import RemoteInferenceConfig
from lerobot.remote_inference import RemoteClient

from agxcave.agxrl.lerobot.async_inference import AgxCaveRobotClient
from agxcave.agxrl.lerobot.remote_contract import save_server_config
from lerobot_remote_helpers import ControlledClient, SimulationRobot, contract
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


def test_playback_rejects_unsupported_contract_before_creating_resources(tmp_path, monkeypatch):
    config = contract()
    config.language.enabled = True
    config_path = tmp_path / "server.yaml"
    save_server_config(config, config_path)
    factory = Mock()
    monkeypatch.setattr(play_lerobot_async, "AgxCaveRobot", factory)
    output_dir = tmp_path / "play"
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        ["lerobot", "client", "task", "test", "--contract", str(config_path), "--output-dir", str(output_dir)]
    )

    with pytest.raises(ValueError, match="ordinary chunks"):
        args.func(args)

    factory.assert_not_called()
    assert not output_dir.exists()

    robot = Mock(spec=AgxCaveRobot)
    client = AgxCaveRobotClient(RemoteInferenceConfig(deployment="test", semantics="task-v1"), robot, config)
    with pytest.raises(ValueError, match="ordinary chunks"):
        client.start()
    robot.connect.assert_not_called()


def test_async_playback_parser_shares_checkpoint_options():
    parser = argparse.ArgumentParser()
    add_client_options(parser)
    args = parser.parse_args(
        [
            "agxcave/task",
            "deployment",
            "--contract",
            "server.yaml",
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
            "--output-dir",
            "run",
        ]
    )
    assert args.task == "agxcave/task" and args.deployment == "deployment"
    assert args.contract == Path("server.yaml") and args.output_dir == Path("run")
    assert args.num_episodes == 2 and args.seed == 42 and args.max_steps == 100
    assert args.headless and args.video and args.render_interval == 2 and args.rcs
    assert args.task_prompt == "lift cube"
    assert not hasattr(args, "device") and not hasattr(args, "path")
    for obsolete in (["--device", "cuda"], ["--actions-per-chunk", "4"], ["--aggregate-fn-name", "average"]):
        with pytest.raises(SystemExit):
            parser.parse_args(["task", "deployment", "--contract", "server.yaml", *obsolete])


def test_async_playback_loads_checkpoint_without_dataset_or_hydra(tmp_path, monkeypatch):
    # Remote clients use deployment metadata and never read local model files.
    config_path = tmp_path / "server.yaml"
    save_server_config(contract(), config_path)
    robot = SimulationRobot()
    factory = Mock(return_value=robot)
    peer = ControlledClient()
    monkeypatch.setattr(play_lerobot_async, "AgxCaveRobot", factory)
    monkeypatch.setattr(RemoteClient, "connect", lambda config: peer)
    output_dir = tmp_path / "play"
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        [
            "lerobot",
            "client",
            "task",
            "test",
            "--contract",
            str(config_path),
            "--output-dir",
            str(output_dir),
            "--num-episodes",
            "2",
            "--headless",
            "--render-interval",
            "0",
            "--rcs",
        ]
    )
    args.agx_args = ["--window", "800", "600"]
    args.func(args)
    cfg = factory.call_args.args[0]
    assert cfg.dataset_id is None and cfg.apply_play_mode
    assert cfg.input_features == ["observation.state"] and cfg.output_features == ["action"]
    assert cfg.policy_features["action"].shape == (1,)
    assert cfg.headless and cfg.render_interval == 0
    assert "--rcs" in cfg.agx_args and "--window" in cfg.agx_args
    assert robot.disconnected and peer.closed.wait(2)
    metadata = json.loads((output_dir / "playback.json").read_text())
    assert metadata["artifact_identity"] == "artifact" and metadata["completed_episodes"] == 2
    assert metadata["status"] == "completed"
    assert metadata["remote"]["chunk_merge"] == "aligned"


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


@pytest.mark.parametrize("episode_limit", [1, 2])
def test_async_client_honors_episode_limit(monkeypatch, episode_limit):
    robot = SimulationRobot(steps_per_episode=1)
    peer = ControlledClient()
    monkeypatch.setattr(RemoteClient, "connect", lambda config: peer)
    client = AgxCaveRobotClient(
        RemoteInferenceConfig(deployment="test", semantics="task-v1"),
        cast(AgxCaveRobot, robot),
        contract(),
        num_episodes=episode_limit,
    )
    try:
        client.start()
        client.control_loop()
        assert robot.episode_index == episode_limit
        assert robot.reset_seeds == ([11] if episode_limit == 2 else [])
    finally:
        client.stop()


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


def test_async_client_stops_when_viewer_closes(monkeypatch):
    from agxcave.agxenvs.sim.simulation_context import ExitException

    robot = SimulationRobot(close_after_waits=0)
    peer = ControlledClient()
    monkeypatch.setattr(RemoteClient, "connect", lambda config: peer)
    client = AgxCaveRobotClient(
        RemoteInferenceConfig(deployment="test", semantics="task-v1"), cast(AgxCaveRobot, robot), contract()
    )
    try:
        client.start()
        with pytest.raises(ExitException, match="viewer session ended"):
            client.control_loop()
        assert robot.steps == 0
    finally:
        client.stop()
    assert robot.disconnected and peer.closed.wait(2)


def test_playback_records_setup_failure_and_closes_environment(tmp_path, monkeypatch):
    config_path = tmp_path / "server.yaml"
    save_server_config(contract(), config_path)
    robot = SimulationRobot()
    monkeypatch.setattr(play_lerobot_async, "AgxCaveRobot", lambda config: robot)

    def disconnected(config):
        raise ConnectionError("server unavailable")

    monkeypatch.setattr(RemoteClient, "connect", disconnected)
    output_dir = tmp_path / "run"
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        [
            "lerobot",
            "client",
            "task",
            "test",
            "--contract",
            str(config_path),
            "--output-dir",
            str(output_dir),
        ]
    )
    args.agx_args = []
    with pytest.raises(ConnectionError, match="server unavailable"):
        args.func(args)
    assert robot.disconnected
    metadata = json.loads((output_dir / "playback.json").read_text())
    assert metadata["status"] == "failed" and metadata["completed_episodes"] == 0
    assert "server unavailable" in metadata["error"]
    with pytest.raises(FileExistsError):
        args.func(args)


@pytest.mark.parametrize("phase", ["start", "control_loop"])
def test_async_playback_records_viewer_shutdown_and_stops_client(tmp_path, monkeypatch, phase):
    from agxcave.agxenvs.sim.simulation_context import ExitException

    config_path = tmp_path / "server.yaml"
    save_server_config(contract(), config_path)
    robot = SimulationRobot()
    client = Mock()
    client.client = ControlledClient()
    operation = client.start if phase == "start" else client.control_loop
    operation.side_effect = ExitException("agxRender viewer session ended")
    monkeypatch.setattr(play_lerobot_async, "AgxCaveRobot", lambda config: robot)
    monkeypatch.setattr(play_lerobot_async, "AgxCaveRobotClient", Mock(return_value=client))
    output_dir = tmp_path / "play"
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        ["lerobot", "client", "task", "test", "--contract", str(config_path), "--output-dir", str(output_dir)]
    )
    args.agx_args = []

    args.func(args)

    client.stop.assert_called_once_with()
    metadata = json.loads((output_dir / "playback.json").read_text())
    assert metadata["status"] == "viewer_closed"
    assert metadata["completed_episodes"] == 0
