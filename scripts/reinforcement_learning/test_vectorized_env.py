import multiprocessing as mp
import numpy as np
import gymnasium as gym
from stable_baselines3.common.vec_env import SubprocVecEnv
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
import agxcave.agxtasks               # task registration

# ------------------------------------------------------------------
# Factory ----------------------------------------------------------
# ------------------------------------------------------------------
def make_env(rank: int, task: str):
    """
    Return a constructor that will be executed in a separate process.
    One SimulationContext per process ⇒ no singleton clash.
    """
    def _init():
        cfg = parse_env_cfg(task, device="cpu",
                            headless=False,        # headless mandatory for RL
                            render_mode="human")     # no viewer in workers
        env = gym.make(task, cfg=cfg)
        #env.seed(rank)                           # deterministic starts
        return env
    return _init

# ------------------------------------------------------------------
# Quick functional check -------------------------------------------
# ------------------------------------------------------------------
if __name__ == "__main__":
    mp.set_start_method("spawn")                 # safest across OSes

    task_id   = "Rock-Capturing-v0"
    n_envs    = 4                                # adjust to CPU core count
    num_steps = 200

    vec_env = SubprocVecEnv(
        [make_env(i, task_id) for i in range(n_envs)],
        start_method="spawn"                     # explicit for clarity
    )

    obs = vec_env.reset()
    for _ in range(num_steps):
        dummy_action = np.zeros((n_envs, 5), dtype=np.float32)
        obs, rew, done, info = vec_env.step(dummy_action)
        print("done",done)
        if done.any():
            vec_env.reset()

    vec_env.close()
    print("Vectorised rollout finished without singleton errors.")
