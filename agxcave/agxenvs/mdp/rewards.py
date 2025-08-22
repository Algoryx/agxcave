from __future__ import annotations
import torch

"""
Action penalties.
"""
# smoothness reward
def action_rate_l2(env) -> torch.Tensor: 
    """Penalize the rate of change of the actions using L2 squared kernel."""
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1)


def action_l2(env) -> torch.Tensor:
    """Penalize the actions using L2 squared kernel."""
    return torch.sum(torch.square(env.action_manager.action), dim=1)


""""
Terminal condition penalty and reward.
"""
def is_alive(env) -> torch.Tensor:
    """Reward for being alive."""
    return (~env.termination_manager.terminated).float()


def is_terminated(env) -> torch.Tensor:
    """Penalize terminated episodes that don't correspond to episodic timeouts."""
    return env.termination_manager.terminated.float()


def success_bonus(env, bonus: float = 5.0) -> torch.Tensor:
    return torch.tensor(float(bonus if env._condition_terminal_condition_2()
                              else 0.0),
                        device=env.device)              # scalar


def dummy_reward_func(env):
    """Dummy reward function that returns a constant reward."""
    return torch.tensor(1.0, device=env.device)