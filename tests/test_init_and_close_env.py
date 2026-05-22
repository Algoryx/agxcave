import sys
import pytest
import gymnasium as gym

from agxcave.agxtasks import get_registered_task_ids
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

try:
    import agx  # noqa: F401
except Exception as exc:
    raise RuntimeError(
        "AGX Dynamics bindings are required for tests in test_init_and_close_env.py. "
        "Install AGX and ensure the environment is configured."
    ) from exc

AGXCAVE_ENV_IDS = sorted(get_registered_task_ids())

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


# Ignoring warnings from numpy 2.2.6 on macos (Fixed in numpy 2.3.1 and later but we support python 3.10 so must stay on 2.2.x)
if sys.platform == "darwin":
    pytestmark = [
        pytest.mark.filterwarnings("ignore:divide by zero encountered in matmul:RuntimeWarning"),
        pytest.mark.filterwarnings("ignore:overflow encountered in matmul:RuntimeWarning"),
        pytest.mark.filterwarnings("ignore:invalid value encountered in matmul:RuntimeWarning"),
    ]


@pytest.mark.parametrize("env_id", AGXCAVE_ENV_IDS)
def test_init_and_close_env_smoke(env_id):
    try:
        cfg = parse_env_cfg(env_id, headless=True)
        cfg.sim.render_interval = 0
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
