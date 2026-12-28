from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch

pytest.importorskip("agxSensor", reason="Source the local AGX Dynamics environment before running camera tests.")

from camera_output_utils import TEST_CAMERA_CFG, CameraOutput

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp.observations import camera, camera_depth, camera_rgb
from agxcave.agxenvs.sensors import OpenPLXCamera
from agxcave.agxenvs.utils.cleanup import CleanupStack


@pytest.mark.parametrize("depth", [False, True])
@pytest.mark.parametrize("has_image", [False, True])
def test_camera_observations_preserve_configured_shape_and_validate_mode(sim_ctx, monkeypatch, depth, has_image):
    output_name = "depth_output" if depth else "color_output"
    with CleanupStack() as cleanup:
        sensor = OpenPLXCamera(TEST_CAMERA_CFG.replace(output_names=(output_name,)))
        cleanup.callback(sensor.close)
        shape = (32, 64, 1) if depth else (32, 64, 3)
        dtype = np.float32 if depth else np.uint8
        output = CameraOutput(output_name, np.full(shape, 128, dtype=dtype) if has_image else None)
        monkeypatch.setattr(sensor._control_interface, "read_as_memoryview", output.read_as_memoryview)
        env = cast(
            ManagerBasedEnv, SimpleNamespace(scene=SimpleNamespace(assets={}, sensors={"camera": sensor}), device="cpu")
        )
        entity = SceneEntityCfg(name="camera")

        raw = camera(env, entity, output_name)
        expected_shape = (1, shape[2], shape[0], shape[1])
        expected_raw = torch.full(
            expected_shape, 128 if has_image else 0, dtype=torch.float32 if depth else torch.uint8
        )
        torch.testing.assert_close(raw, expected_raw)

        observation = (camera_depth if depth else camera_rgb)(env, entity, output_name)
        assert observation.shape == expected_shape
        assert observation.dtype == torch.float32
        torch.testing.assert_close(
            observation, torch.full_like(observation, (128 if depth else 128 / 255) if has_image else 0)
        )

        with pytest.raises(RuntimeError, match="output should have"):
            (camera_rgb if depth else camera_depth)(env, entity, output_name)


@pytest.fixture
def depth_camera_env():
    depths = np.array([0.1, 0.5, 2.5, 8.0, 3_073_870.5, np.nan, np.inf, -np.inf], dtype=np.float32)
    sensor = SimpleNamespace(data={"depth_output": depths.copy().reshape(1, -1, 1)})
    env = cast(ManagerBasedEnv, SimpleNamespace(scene=SimpleNamespace(sensors={"camera": sensor}), device="cpu"))
    return env, SceneEntityCfg(name="camera"), depths


def test_camera_depth_filters_measurements_before_optional_normalization(depth_camera_env):
    env, entity, depths = depth_camera_env
    filtered = camera_depth(env, entity, "depth_output", invalid_value=0.0, valid_depth_range=(0.5, 8.0))
    expected = torch.tensor([0.0, 0.5, 2.5, 8.0, 0.0, 0.0, 0.0, 0.0]).reshape(1, 1, 1, -1)
    torch.testing.assert_close(filtered, expected)

    normalized = camera_depth(
        env, entity, "depth_output", max_depth=5.0, invalid_value=1.0, valid_depth_range=(0.5, 8.0)
    )
    torch.testing.assert_close(normalized.flatten(), torch.tensor([0.2, 0.1, 0.5, 1.0, 0.2, 0.2, 0.2, 0.2]))

    unfiltered = camera_depth(env, entity, "depth_output", invalid_value=0.0)
    torch.testing.assert_close(unfiltered.flatten(), torch.from_numpy(np.where(np.isfinite(depths), depths, 0.0)))
    raw = camera_depth(env, entity, "depth_output")
    torch.testing.assert_close(raw.flatten(), torch.from_numpy(depths), equal_nan=True)


@pytest.mark.parametrize(
    "bounds",
    [(-1.0, 8.0), (2.0, 2.0), (8.0, 2.0), (np.nan, 8.0), (0.0, np.inf)],
)
def test_camera_depth_rejects_invalid_range(depth_camera_env, bounds):
    env, entity, _ = depth_camera_env
    with pytest.raises(ValueError, match="valid_depth_range"):
        camera_depth(env, entity, "depth_output", invalid_value=0.0, valid_depth_range=bounds)


def test_camera_depth_range_requires_replacement(depth_camera_env):
    env, entity, _ = depth_camera_env
    with pytest.raises(ValueError, match="invalid_value"):
        camera_depth(env, entity, "depth_output", valid_depth_range=(0.0, 8.0))
