"""Action providers for the simple command-line agents."""

import numpy as np
from gymnasium.spaces import Box, Space


def zero_action(action_space: Space) -> np.ndarray:
    """Return a zero vector for a continuous action space."""
    if not isinstance(action_space, Box):
        raise TypeError(f"Zero-agent requires a Box action space, got {type(action_space).__name__}.")
    action = np.zeros(action_space.shape, dtype=action_space.dtype)
    if not action_space.contains(action):
        raise ValueError("Zero action is outside the action space bounds.")
    return action
