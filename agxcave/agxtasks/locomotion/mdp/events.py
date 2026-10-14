from agxcave.agxenvs.manager_based_env import ManagerBasedEnv


def reset_episode_step_count(env: ManagerBasedEnv) -> None:
    """Legacy helper; the environment now clears this counter before reset events."""
    env.step_count = 0
