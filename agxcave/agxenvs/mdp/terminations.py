import torch


def time_out(env, limit: int):
    # env.step_count you track in your ManagerBasedEnv
    timed_out = env.step_count >= limit
    return torch.tensor([timed_out], device='cpu')# device=env.device)
