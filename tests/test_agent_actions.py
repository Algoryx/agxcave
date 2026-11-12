import numpy as np
import pytest
from gymnasium.spaces import Box, Discrete

from agxcave.cli.agent_actions import zero_action


def test_zero_action_matches_box_shape_and_dtype():
    action_space = Box(low=-1, high=1, shape=(3,), dtype=np.float32)

    action = zero_action(action_space)

    assert action.shape == (3,)
    assert action.dtype == np.float32
    assert np.array_equal(action, np.zeros(3, dtype=np.float32))


def test_zero_action_rejects_zero_outside_box_bounds():
    with pytest.raises(ValueError, match="outside the action space bounds"):
        zero_action(Box(low=1, high=2, shape=(2,), dtype=np.float32))


def test_zero_action_rejects_non_box_action_space():
    with pytest.raises(TypeError, match="requires a Box action space"):
        zero_action(Discrete(3))
