# mdp.py
import torch

def cart_out_of_bounds(env, cart_name: str, x_limit: float):
    pos = env.cart.body.getPosition()
    # for a vectorized env this returns a (num_envs,3), here just one
    # but wrap it in a tensor of shape (num_envs,)
    oob = abs(pos.x()) > x_limit
    return torch.tensor([oob], device=env.device)

def time_out(env, limit: int):
    # env.step_count you track in your ManagerBasedEnv
    timed_out = env.step_count >= limit
    return torch.tensor([timed_out], device='cpu')# device=env.device)
