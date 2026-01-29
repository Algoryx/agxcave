import pytest
import gymnasium as gym

import agxcave.agxtasks  # noqa: F401 - task registration
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

try:
    import agx  # noqa: F401
except Exception as exc:
    raise RuntimeError(
        "AGX Dynamics bindings are required for tests in test_init_and_close_env.py. "
        "Install AGX and ensure the environment is configured."
    ) from exc

gym_envs = set(gym.registry.keys())
registered_envs = set(gym.registry.keys())
agxcave_envs = registered_envs - gym_envs
if not agxcave_envs:
    agxcave_envs = {env_id for env_id in registered_envs if env_id.startswith("AgxCave-")}
AGXCAVE_ENV_IDS = sorted(agxcave_envs)

if not AGXCAVE_ENV_IDS:
    pytest.skip("No AgxCave environments registered.", allow_module_level=True)


def _cleanup_simulation_context():
    try:
        from agxcave.agxenvs.sim import SimulationContext
    except Exception:
        return

    sim_ctx = getattr(SimulationContext, "_singleton", None)
    if sim_ctx is not None:
        try:
            sim_ctx.close()
        except Exception:
            pass


@pytest.mark.parametrize("env_id", AGXCAVE_ENV_IDS)
def test_init_and_close_env_smoke(env_id):
    try:
        cfg = parse_env_cfg(env_id, headless=True)
        if hasattr(cfg.sim, "render_mode"):
            cfg.sim.render_mode = None
        env = gym.make(env_id, cfg=cfg)
    except Exception:
        _cleanup_simulation_context()
        raise

    try:
        env.reset()
        for _ in range(5):
            action = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                env.reset()
    finally:
        env.close()
