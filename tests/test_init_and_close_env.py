import pytest
import gymnasium as gym

from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxtasks import get_registered_task_ids
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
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


@pytest.mark.parametrize("task_id", AGXCAVE_TASK_IDS)
def test_init_and_close_env_smoke(task_id, tmp_path):
    env_cfg = parse_env_cfg(task_id, headless=True, render_interval=0)
    for name, asset_cfg in vars(env_cfg.scene).items():
        if isinstance(asset_cfg, TerrainBaseCfg) and isinstance(asset_cfg.heightfield, HeightfieldGeneratorCfg):
            # tmp_path is unique per test, including across pytest workers.
            # This prevents race conditions when running pytest multithreaded.
            asset_cfg.heightfield.recipe.set_parameter("folder", str(tmp_path / name))
    with CleanupStack() as cleanup:
        env = gym.make(task_id, cfg=env_cfg)
        cleanup.callback(env.close)
        env.reset()
        for _ in range(5):
            action = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                env.reset()
