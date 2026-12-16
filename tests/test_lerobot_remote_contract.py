"""Validate exported deployment contracts, canonical observations and server independence."""

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import torch
from lerobot.configs import PreTrainedConfig
from lerobot.inference import FeatureSpec
from lerobot.remote_inference.codec import RGBImage, decode_message, encode_message
from lerobot.transport.protocol import Envelope, MessageType
from lerobot_remote_helpers import ACTION, SimulationRobot, contract

from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobot, AgxCaveRobotConfig
from agxcave.agxrl.lerobot.async_inference import prepare_remote_observation
from agxcave.agxrl.lerobot.remote_contract import (
    feature_spec,
    load_server_config,
    save_server_config,
    validate_environment_contract,
    validate_playback_contract,
)
from agxcave.cli.play_async import export_lerobot_contract_impl as exporter
from agxcave.cli.play_async import serve_lerobot_async_impl as server
from agxcave.cli.play_async.play_async_cli import configure_parser


def test_server_config_roundtrip_is_native_yaml_and_requires_explicit_overwrite(tmp_path):
    path = tmp_path / "deployment.yaml"
    expected = contract()
    save_server_config(expected, path)
    assert "python/" not in path.read_text()
    assert load_server_config(path) == expected
    with pytest.raises(FileExistsError):
        save_server_config(expected, path)
    replacement = replace(expected, deployment="replacement")
    save_server_config(replacement, path, overwrite=True)
    assert load_server_config(path) == replacement


@pytest.mark.parametrize(
    "modes, language_enabled, action",
    [
        (["chunk", "rtc_guided"], False, ACTION),
        (["chunk"], True, ACTION),
        (["chunk"], False, replace(ACTION, name="other_action")),
        (["chunk"], False, replace(ACTION, names=())),
    ],
)
def test_server_accepts_native_configurations_outside_playback_scope(
    tmp_path, monkeypatch, modes, language_enabled, action
):
    config = contract()
    config.execution.supported_modes = modes
    config.language.enabled = language_enabled
    config.action_feature = action
    path = tmp_path / "deployment.yaml"
    save_server_config(config, path)
    monkeypatch.setattr(server, "register_third_party_plugins", Mock())
    serve = Mock()
    monkeypatch.setattr(server, "serve", serve)

    server.run_server(argparse.Namespace(config=path, model=None, device=None))

    serve.assert_called_once_with(config)
    loaded = load_server_config(path)
    with pytest.raises(ValueError, match="ordinary chunks|ordered component names"):
        validate_playback_contract(loaded)


def test_playback_contract_requires_action_feature():
    config = contract()
    config.action_feature = None
    with pytest.raises(ValueError, match="ordered component names"):
        validate_playback_contract(config)


@pytest.mark.parametrize("interval, names", [(0.02, ["motor"]), (0.01, ["other_motor"])])
def test_environment_contract_rejects_rate_and_component_mismatches(interval, names):
    features = SimulationRobot().features
    features["action"]["names"] = names
    with pytest.raises(ValueError, match="mismatch|differs"):
        validate_environment_contract(contract(), features, interval)


def test_environment_contract_requires_all_selected_groups():
    features = SimulationRobot().features
    del features["observation.state"]
    with pytest.raises(ValueError, match="missing"):
        validate_environment_contract(contract(), features, 0.01)


def test_environment_contract_rejects_a_selected_depth_input():
    name = "observation.images.range"
    features = SimulationRobot().features
    features[name] = {"dtype": "image", "shape": (1, 8, 12), "info": {"is_depth_map": True, "depth_unit": "m"}}
    deployment = contract()
    deployment.features.append(FeatureSpec(name, (1, 8, 12), "float32", semantics="metric depth"))

    with pytest.raises(ValueError, match="Depth input .* requires synchronous playback"):
        validate_environment_contract(deployment, features, 0.01)


def test_contract_image_shape_and_vector_component_order():
    image = feature_spec(
        "observation.images.camera",
        {"dtype": "image", "shape": (3, 8, 12), "names": ["channel", "height", "width"]},
        "rgb-v1",
    )
    assert image.shape == (8, 12, 3) and image.kind == "rgb" and image.dtype == "uint8" and image.names == ()
    vector = feature_spec(
        "observation.environment_state", {"dtype": "float32", "shape": (2,), "names": ["object", "target"]}, "state-v1"
    )
    assert vector.names == ("object", "target")


@pytest.mark.parametrize("image_type", ["image", "video"])
@pytest.mark.parametrize("normalized", [False, True])
def test_robot_camera_observations_roundtrip_through_remote_rgb_codec(image_type, normalized):
    robot = AgxCaveRobot(AgxCaveRobotConfig(task="task", policy_features={}))
    name = "observation.images.camera"
    robot.features = {name: {"dtype": image_type, "shape": (3, 2, 4)}}
    pixels = torch.tensor([0, 1, 127, 128, 254, 255], dtype=torch.uint8).repeat(4).reshape(1, 3, 2, 4)
    image = pixels.float() / 255 if normalized else pixels
    robot.obs = {"images": {"camera": image}}
    robot._env = Mock(spec=gym.Env)
    robot._is_connected = True

    observation = prepare_remote_observation(robot.get_observation(), robot.features)
    message = Envelope(
        MessageType.OBSERVATION,
        instance_id="instance",
        session_id="session",
        request_id="request",
        body={"features": {name: RGBImage(observation[name], encoding="raw")}},
    )
    decoded = decode_message(encode_message(message))
    expected = pixels[0].permute(1, 2, 0).numpy()
    np.testing.assert_array_equal(decoded.body["features"][name], expected)
    assert observation[name].dtype == np.uint8
    np.testing.assert_array_equal(image, pixels.float() / 255 if normalized else pixels)


def test_canonical_observation_preserves_duplicate_component_names_across_groups():
    robot = AgxCaveRobot(AgxCaveRobotConfig(task="task", dataset_id=None, policy_features={}))
    robot.features = {
        "observation.state": {"dtype": "float32", "names": ["position", "velocity"]},
        "observation.environment_state": {"dtype": "float32", "names": ["position", "velocity"]},
        "observation.images.camera": {"dtype": "image", "shape": (3, 8, 12)},
        "observation.other_images.camera": {"dtype": "image", "shape": (3, 8, 12)},
        "action": {"dtype": "float32"},
    }
    robot.obs = {
        "state": torch.tensor([[1.0, 2.0]]),
        "environment_state": torch.tensor([[3.0, 4.0]]),
        "images": {"camera": torch.zeros((1, 3, 8, 12), dtype=torch.uint8)},
        "other_images": {"camera": torch.ones((1, 3, 8, 12), dtype=torch.uint8)},
    }
    robot._env = Mock(spec=gym.Env)
    robot._is_connected = True
    flat = robot.get_observation()
    assert set(flat) == set(robot.observation_features)
    assert flat["observation.state.position"] == 1.0
    assert flat["observation.environment_state.position"] == 3.0
    assert robot.observation_features["observation.state.position"] is float
    assert robot.observation_features["observation.images.camera"] == (8, 12, 3)
    assert all(isinstance(value, float) for name, value in flat.items() if not isinstance(value, np.ndarray))
    result = prepare_remote_observation(flat, robot.features)
    np.testing.assert_array_equal(result["observation.state"], [1.0, 2.0])
    np.testing.assert_array_equal(result["observation.environment_state"], [3.0, 4.0])
    assert result["observation.state"].dtype == np.float32
    assert result["observation.images.camera"].shape == (8, 12, 3)
    assert result["observation.images.camera"].dtype == np.uint8
    assert np.all(result["observation.images.camera"] == 0)
    assert np.all(result["observation.other_images.camera"] == 1)
    robot.hold()
    robot._env.step.assert_not_called()


@pytest.mark.parametrize("connected", [False, True])
def test_robot_observation_requires_connection_and_current_sensory_data(connected):
    robot = AgxCaveRobot(AgxCaveRobotConfig(task="task", policy_features={}))
    if connected:
        robot._env = Mock(spec=gym.Env)
        robot._is_connected = True
    with pytest.raises(RuntimeError, match="Missing observation" if connected else "not connected"):
        robot.get_observation()


@pytest.mark.parametrize("policy_type, temporal_ensemble_coeff", [("act", None), ("diffusion", None), ("act", 0.1)])
@pytest.mark.parametrize(
    "deployment, semantics", [("test", "task-v1"), (None, None), ("custom", None), (None, "custom-v2")]
)
def test_contract_export_selects_checkpoint_features_and_closes_environment(
    tmp_path, monkeypatch, capsys, policy_type, temporal_ensemble_coeff, deployment, semantics
):
    monkeypatch.chdir(tmp_path)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "type": policy_type,
                "temporal_ensemble_coeff": temporal_ensemble_coeff,
                "input_features": {
                    "observation.state": {"shape": [2]},
                    "observation.images.camera": {"shape": [3, 8, 12]},
                },
                "output_features": {"action": {"shape": [1]}},
            }
        )
    )
    features = SimulationRobot().features
    features["observation.images.camera"] = {
        "dtype": "image",
        "shape": (3, 8, 12),
        "names": ["channel", "height", "width"],
    }
    features["observation.unused"] = {"dtype": "float32", "shape": (1,), "names": ["unused"]}
    features["observation.images.unused_depth"] = {
        "dtype": "image",
        "shape": (1, 8, 12),
        "info": {"is_depth_map": True, "depth_unit": "m"},
    }
    env = Mock()
    env.unwrapped.step_dt = 0.01
    monkeypatch.setattr(exporter, "create_env", Mock(return_value=env))
    monkeypatch.setattr(exporter, "get_features_from_env", lambda env: features)
    overrides = []
    if deployment is not None:
        overrides.extend(["--deployment", deployment])
    if semantics is not None:
        overrides.extend(["--semantics", semantics])
    if deployment is not None or semantics is not None:
        overrides.extend(["--output", str(tmp_path / "custom-deployment.yaml")])
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        [
            "lerobot",
            "export-contract",
            "agxcave/Task-v0",
            str(model),
            *overrides,
        ]
    )
    expected_output = tmp_path / "custom-deployment.yaml" if overrides else Path("deployment.yaml")
    assert args.output == expected_output
    args.func(args)
    result = load_server_config(args.output)
    assert result.execution.action_fps == 100 and result.robot_type == "agxcave/Task-v0"
    assert result.deployment == (deployment or f"agxcave-Task-v0-{policy_type}")
    assert result.semantics == (semantics or "agxcave/Task-v0")
    assert all(feature.semantics == result.semantics for feature in result.features)
    assert result.action_feature is not None and result.action_feature.semantics == result.semantics
    output = capsys.readouterr().out
    assert f"deployment={result.deployment}" in output and f"semantics={result.semantics}" in output
    assert [feature.name for feature in result.features] == ["observation.state", "observation.images.camera"]
    assert result.features[1].shape == (8, 12, 3)
    env.close.assert_called_once()
    original = args.output.read_bytes()
    with pytest.raises(FileExistsError, match="--overwrite"):
        args.func(args)
    assert args.output.read_bytes() == original
    args.overwrite = True
    args.deployment = "replacement"
    args.func(args)
    assert load_server_config(args.output).deployment == "replacement"
    assert env.close.call_count == 2


@pytest.mark.parametrize("info", [{"is_depth_map": True, "depth_unit": "m"}, {"depth_normalization_max_m": 8.0}])
def test_contract_export_rejects_depth_checkpoint(tmp_path, monkeypatch, info):
    name = "observation.images.range"
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "type": "act",
                "input_features": {name: {"shape": [1, 8, 12]}},
                "output_features": {"action": {"shape": [1]}},
            }
        ),
        encoding="utf-8",
    )
    env = Mock()
    env.unwrapped.step_dt = 0.01
    features = SimulationRobot().features
    features[name] = {"dtype": "image", "shape": (1, 8, 12), "info": info}
    monkeypatch.setattr(exporter, "create_env", Mock(return_value=env))
    monkeypatch.setattr(exporter, "get_features_from_env", lambda env: features)
    output = tmp_path / "deployment.yaml"
    args = configure_parser(argparse.ArgumentParser()).parse_args(
        ["lerobot", "export-contract", "task", str(model), "--output", str(output)]
    )

    with pytest.raises(ValueError, match="Depth input .* requires synchronous playback"):
        args.func(args)

    assert not output.exists()
    env.close.assert_called_once()


@pytest.mark.parametrize("existing_output", [False, True])
def test_contract_export_closes_on_incompatible_checkpoint(tmp_path, monkeypatch, existing_output):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "type": "act",
                "input_features": {"observation.state": {"shape": [99]}},
                "output_features": {"action": {"shape": [1]}},
            }
        )
    )
    env = Mock()
    monkeypatch.setattr(exporter, "create_env", Mock(return_value=env))
    monkeypatch.setattr(exporter, "get_features_from_env", lambda env: SimulationRobot().features)
    output = tmp_path / "out.yaml"
    if existing_output:
        output.write_text("existing configuration")
    with pytest.raises(ValueError, match="does not match"):
        exporter.run_export(argparse.Namespace(path=model, output=output, task="task", overwrite=True))
    env.close.assert_called_once()
    if existing_output:
        assert output.read_text() == "existing configuration"
    else:
        assert not output.exists()


@pytest.mark.parametrize("model, device", [(None, None), ("server-checkpoint", "cuda")])
def test_server_passes_native_config_without_loading_policy(tmp_path, monkeypatch, model, device):
    path = tmp_path / "deployment.yaml"
    save_server_config(contract(), path)
    monkeypatch.setattr(
        PreTrainedConfig, "from_pretrained", lambda *args, **kwargs: pytest.fail("Wrapper must not load the policy")
    )
    serve = Mock()
    monkeypatch.setattr(server, "serve", serve)
    args = argparse.Namespace(config=path, model=model, device=device)
    server.run_server(args)
    serve.assert_called_once()
    cfg = serve.call_args.args[0]
    assert cfg.model.repo_or_path == (model or "unused") and cfg.model.device == (device or "cpu")


@pytest.mark.parametrize(
    "upstream_error",
    [
        None,
        ValueError("Unsupported remote policy configuration"),
        ValueError("Chunk inference does not support temporal ensembling."),
    ],
)
def test_server_delegates_policy_validation_to_lerobot(tmp_path, monkeypatch, upstream_error):
    path = tmp_path / "deployment.yaml"
    save_server_config(contract(), path)
    serve = Mock(side_effect=upstream_error)
    monkeypatch.setattr(server, "serve", serve)
    args = argparse.Namespace(config=path, model=None, device=None)

    if upstream_error is None:
        server.run_server(args)
    else:
        with pytest.raises(ValueError) as error:
            server.run_server(args)
        assert error.value is upstream_error
    serve.assert_called_once()
    assert serve.call_args.args[0] == contract()


def test_server_import_does_not_require_agx():
    script = """
import sys
from importlib.abc import MetaPathFinder
class RejectAgx(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("agx", "agxPythonModules")) and not fullname.startswith("agxcave"):
            raise AssertionError("Server attempted to import AGX: " + fullname)
sys.meta_path.insert(0, RejectAgx())
from agxcave.cli.play_async.serve_lerobot_async_impl import run_server
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.returncode == 0, result.stdout + result.stderr
