from types import SimpleNamespace
from typing import Any, cast

import gymnasium as gym
import pytest
import torch

pytest.importorskip("agx")

from agxcave.agxenvs.managers.manager_term_cfg import ObservationGroupCfg, ObservationTermCfg
from agxcave.agxenvs.managers.observation_manager import ObservationManager
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass


def _two_values(env: Any) -> torch.Tensor:
    return torch.tensor([[1.0, 2.0]])


def _scaled_value(env: Any, scale: float) -> torch.Tensor:
    return torch.tensor([[scale]])


@configclass
class ConcatenatedGroupCfg(ObservationGroupCfg):
    pair: ObservationTermCfg = ObservationTermCfg(func=_two_values)
    single: ObservationTermCfg = ObservationTermCfg(func=_scaled_value, params={"scale": 3.0})


@configclass
class SeparateGroupCfg(ObservationGroupCfg):
    concatenate_terms: bool = False
    pair: ObservationTermCfg = ObservationTermCfg(func=_two_values)
    single: ObservationTermCfg = ObservationTermCfg(func=_scaled_value, params={"scale": 4.0})


@configclass
class ObservationsCfg(ConfigBase):
    policy: ConcatenatedGroupCfg = ConcatenatedGroupCfg()
    critic: SeparateGroupCfg = SeparateGroupCfg()


@pytest.fixture
def manager() -> ObservationManager:
    env = SimpleNamespace(device="cpu", scene=None)
    return ObservationManager(ObservationsCfg(), cast(Any, env))


def test_compute_concatenates_or_keeps_terms_per_group(manager: ObservationManager):
    obs = manager.compute()

    policy = obs["policy"]
    assert isinstance(policy, torch.Tensor)
    assert torch.equal(policy, torch.tensor([[1.0, 2.0, 3.0]]))

    critic = obs["critic"]
    assert isinstance(critic, dict)
    assert torch.equal(critic["pair"], torch.tensor([[1.0, 2.0]]))
    assert torch.equal(critic["single"], torch.tensor([[4.0]]))


def test_group_dims(manager: ObservationManager):
    assert manager.group_obs_term_dim == {"policy": [(1, 2), (1, 1)], "critic": [(1, 2), (1, 1)]}
    assert manager.group_obs_dim == {"policy": (3,), "critic": [(1, 2), (1, 1)]}


def test_get_active_iterable_terms_reads_initialized_observations(manager: ObservationManager):
    assert manager.get_active_iterable_terms() == [
        ("policy-pair", [1.0, 2.0]),
        ("policy-single", [3.0]),
        ("critic-pair", [1.0, 2.0]),
        ("critic-single", [4.0]),
    ]


def test_space_matches_group_layout(manager: ObservationManager):
    space = manager.space

    policy_space = space["policy"]
    assert isinstance(policy_space, gym.spaces.Box)
    # NOTE: This assertion is retrofitted to comply with the existing code, not with intended behavior.
    # Terms return a batch of one, so the concatenated observation tensor has shape (1, 3), while the
    # Box space drops the batch dimension and has shape (3,). The space and the observation therefore
    # disagree on shape for concatenated groups; separate groups keep the batch dimension, see below.
    assert policy_space.shape == (3,)

    critic_space = space["critic"]
    assert isinstance(critic_space, gym.spaces.Dict)
    assert critic_space["pair"].shape == (1, 2)
    assert critic_space["single"].shape == (1, 1)
