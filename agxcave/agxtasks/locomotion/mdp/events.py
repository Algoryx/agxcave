import numpy as np

from agxcave.agxenvs.manager_based_env import ManagerBasedEnv

from . import contact_utils


def reset_episode_step_count(env: ManagerBasedEnv) -> None:
    """Initialize the counter used by reset-time gait-phase observations.

    ManagerBasedEnv resets ``step_count`` after computing reset observations.
    This task uses the counter in its observations, so it must be initialized
    here until the framework reset ordering changes.
    """
    env.step_count = 0


def reset_gait_phase(env: ManagerBasedEnv, base_cycle_time: float = 0.64) -> None:
    """Clear derived contact state, randomize gait phase, and initialize cycle time once."""
    contact_utils.clear_contact_cache(env)
    env.gait_phase_offset = float(np.random.uniform(0.0, 1.0))

    if not hasattr(env, "cycle_time"):
        env.cycle_time = base_cycle_time
