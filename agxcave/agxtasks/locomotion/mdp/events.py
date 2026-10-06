from agxcave.agxenvs.manager_based_env import ManagerBasedEnv


def reset_episode_step_count(env: ManagerBasedEnv) -> None:
    """Initialize the counter used by reset-time gait-phase observations.

    ManagerBasedEnv resets ``step_count`` after computing reset observations.
    This task uses the counter in its observations, so it must be initialized
    here until the framework reset ordering changes.
    """
    env.step_count = 0
