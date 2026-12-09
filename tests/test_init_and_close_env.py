from typing import cast

import pytest
import gymnasium as gym
import agxRender

from agxcave.agxtasks import get_registered_task_ids
from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxenvs.sensors import CameraSensorCfg
from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg
from agxcave.agxenvs.terrains.terrain_model_cfg import TerrainBaseCfg

try:
    import agx  # noqa: F401
except Exception as exc:
    raise RuntimeError(
        "AGX Dynamics bindings are required for tests in test_init_and_close_env.py. "
        "Install AGX and ensure the environment is configured."
    ) from exc

AGXCAVE_TASK_IDS = sorted(get_registered_task_ids())

if not AGXCAVE_TASK_IDS:
    pytest.skip("No AgxCave environments registered.", allow_module_level=True)

CAMERA_TASK_IDS = [
    task_id
    for task_id in AGXCAVE_TASK_IDS
    if any(
        isinstance(asset_cfg, CameraSensorCfg)
        for asset_cfg in vars(parse_env_cfg(task_id, headless=True, render_interval=0).scene).values()
    )
]


def _cleanup_simulation_context():
    try:
        from agxcave.agxenvs.sim import SimulationContext
    except Exception:
        return

    sim_ctx = SimulationContext._singleton
    if sim_ctx is not None:
        try:
            sim_ctx.close()
        except Exception:
            pass


def _make_env(task_id, tmp_path, *, render_interval=0):
    try:
        env_cfg = parse_env_cfg(task_id, headless=True, render_interval=render_interval)
        for name, asset_cfg in vars(env_cfg.scene).items():
            if isinstance(asset_cfg, TerrainBaseCfg) and isinstance(asset_cfg.heightfield, HeightfieldGeneratorCfg):
                # tmp_path is unique per test, including across pytest workers.
                # This prevents race conditions when running pytest multithreaded.
                asset_cfg.heightfield.recipe.set_parameter("folder", str(tmp_path / name))
        return gym.make(task_id, cfg=env_cfg)
    except Exception:
        _cleanup_simulation_context()
        raise


@pytest.mark.parametrize("task_id", CAMERA_TASK_IDS)
def test_camera_env_initializes_without_rendering(task_id, tmp_path):
    assert not agxRender.getRuntimeFoundationStatus().renderContextReady
    env = _make_env(task_id, tmp_path)
    try:
        assert cast(ManagerBasedEnv, env.unwrapped).app is None
        assert not agxRender.getRuntimeFoundationStatus().renderContextReady
    finally:
        env.close()


@pytest.mark.parametrize(
    "task_id",
    [
        pytest.param(task_id, marks=pytest.mark.requires_gpu if task_id in CAMERA_TASK_IDS else ())
        for task_id in AGXCAVE_TASK_IDS
    ],
)
def test_init_and_close_env_smoke(task_id, tmp_path):
    render_interval = 1 if task_id in CAMERA_TASK_IDS else 0
    env = _make_env(task_id, tmp_path, render_interval=render_interval)
    try:
        env.reset()
        for _ in range(5):
            action = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                env.reset()
    finally:
        env.close()
