import numpy as np
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv


def reset_gait_phase(env: ManagerBasedEnv, base_cycle_time: float = 0.64) -> None:
    """Randomize the gait phase at episode reset and initialize cycle time once."""
    env.gait_phase_offset = float(np.random.uniform(0.0, 1.0))

    if not hasattr(env, "cycle_time"):
        env.cycle_time = base_cycle_time
