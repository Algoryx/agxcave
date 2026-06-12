import random

import numpy as np
import pytest
import torch

try:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
except Exception:
    pytest.skip(
        "AGX Dynamics bindings are required to import ManagerBasedEnv.",
        allow_module_level=True,
    )


def test_manager_based_env_seed_controls_reset_random_generators():
    ManagerBasedEnv.seed(1234)
    python_value = random.random()
    numpy_value = np.random.uniform()
    torch_value = torch.rand(())

    ManagerBasedEnv.seed(1234)

    assert random.random() == python_value
    assert np.random.uniform() == numpy_value
    assert torch.rand(()) == torch_value
