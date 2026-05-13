import torch


def time_out(env, limit: int):
    # env.step_count you track in your ManagerBasedEnv
    timed_out = env.step_count >= limit

    if timed_out:
        env.extras["termination_reason"] = "fail"

    return torch.tensor([timed_out], device=env.device)
