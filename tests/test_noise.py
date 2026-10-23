from types import SimpleNamespace
from typing import Any, Literal, cast

import pytest
import torch

pytest.importorskip("agx")

from agxcave.agxenvs.managers.manager_term_cfg import ObservationGroupCfg, ObservationTermCfg
from agxcave.agxenvs.managers.observation_manager import ObservationManager
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs.utils.noise import (
    ConstantNoiseCfg,
    GaussianNoiseCfg,
    NoiseModel,
    NoiseModelCfg,
    NoiseModelWithAdditiveBias,
    NoiseModelWithAdditiveBiasCfg,
    UniformNoiseCfg,
)

DATA = torch.tensor([[1.0, 2.0, 3.0]])

Operation = Literal["add", "scale", "abs"]


def _apply(cfg) -> torch.Tensor:
    # Same call as ObservationManager uses for observation noise.
    return cfg.func(DATA, cfg)


@pytest.mark.parametrize(
    ("operation", "expected"),
    [("add", [[1.5, 2.5, 3.5]]), ("scale", [[0.5, 1.0, 1.5]]), ("abs", [[0.5, 0.5, 0.5]])],
)
def test_constant_noise_operations(operation: Operation, expected: list[list[float]]):
    assert _apply(ConstantNoiseCfg(bias=0.5, operation=operation)).tolist() == expected


@pytest.mark.parametrize(
    ("operation", "expected"),
    [("add", [[3.0, 4.0, 5.0]]), ("scale", [[2.0, 4.0, 6.0]]), ("abs", [[2.0, 2.0, 2.0]])],
)
def test_uniform_noise_with_equal_bounds_is_deterministic(operation: Operation, expected: list[list[float]]):
    assert _apply(UniformNoiseCfg(n_min=2.0, n_max=2.0, operation=operation)).tolist() == expected


def test_uniform_noise_stays_within_bounds():
    cfg = UniformNoiseCfg(n_min=-0.1, n_max=0.1)

    noisy = cfg.func(torch.zeros(1000), cfg)

    assert noisy.min() >= -0.1
    assert noisy.max() <= 0.1


@pytest.mark.parametrize(
    ("operation", "expected"),
    [("add", [[2.0, 3.0, 4.0]]), ("scale", [[1.0, 2.0, 3.0]]), ("abs", [[1.0, 1.0, 1.0]])],
)
def test_gaussian_noise_with_zero_std_is_mean(operation: Operation, expected: list[list[float]]):
    assert _apply(GaussianNoiseCfg(mean=1.0, std=0.0, operation=operation)).tolist() == expected


def test_unknown_operation_raises_value_error():
    cfg = ConstantNoiseCfg(bias=0.5, operation=cast(Any, "invalid"))

    with pytest.raises(ValueError, match="Unknown operation"):
        _apply(cfg)


def test_noise_model_applies_noise_cfg():
    model = NoiseModel(NoiseModelCfg(noise_cfg=ConstantNoiseCfg(bias=1.0)), num_envs=1, device="cpu")

    assert model.apply(DATA).tolist() == [[2.0, 3.0, 4.0]]


def test_noise_model_with_additive_bias_samples_bias_on_reset():
    cfg = NoiseModelWithAdditiveBiasCfg(
        noise_cfg=ConstantNoiseCfg(bias=0.0),
        bias_noise_cfg=ConstantNoiseCfg(bias=0.5),
    )
    model = NoiseModelWithAdditiveBias(cfg, num_envs=1, device="cpu")
    assert model.apply(DATA).tolist() == [[1.0, 2.0, 3.0]]

    model.reset()

    assert model.apply(DATA).tolist() == [[1.5, 2.5, 3.5]]


def _value(env: Any) -> torch.Tensor:
    return DATA.clone()


@configclass
class _NoisyGroupCfg(ObservationGroupCfg):
    enable_corruption: bool = True
    value: ObservationTermCfg = ObservationTermCfg(func=_value, noise=ConstantNoiseCfg(bias=1.0))


@configclass
class _NoiseDisabledGroupCfg(_NoisyGroupCfg):
    enable_corruption: bool = False


@configclass
class _ObservationsCfg(ConfigBase):
    noisy: _NoisyGroupCfg = _NoisyGroupCfg()
    clean: _NoiseDisabledGroupCfg = _NoiseDisabledGroupCfg()


def test_observation_manager_applies_noise_only_when_corruption_is_enabled():
    manager = ObservationManager(_ObservationsCfg(), cast(Any, SimpleNamespace(device="cpu", scene=None)))

    obs = manager.compute()

    assert cast(torch.Tensor, obs["noisy"]).tolist() == [[2.0, 3.0, 4.0]]
    assert cast(torch.Tensor, obs["clean"]).tolist() == [[1.0, 2.0, 3.0]]
