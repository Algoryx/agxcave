"""Time-based history through real ObservationManager construction and public calls."""

from typing import Callable, cast
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("agx")

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import ObservationGroupCfg, ObservationTermCfg
from agxcave.agxenvs.managers.observation_manager import ObservationManager
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.noise import NoiseCfg


class Clock:
    def __init__(self):
        self.timestamp = 0.0

    def getTimeStamp(self) -> float:
        return self.timestamp


class HistoryEnv:
    """Only the concrete environment surface used by these observation terms/manager."""

    def __init__(self, dt: float = 0.02):
        self.step_dt = dt
        self.sim = Clock()
        self.device = "cpu"
        self.scene = None
        self.value = torch.tensor([[0.0, 10.0]])
        self.calls = 0


def values(env: ManagerBasedEnv, offset: float = 0.0) -> torch.Tensor:
    source = cast(HistoryEnv, env)
    source.calls += 1
    return source.value if offset == 0.0 else source.value + offset


@configclass
class HistoryGroup(ObservationGroupCfg):
    value: ObservationTermCfg = ObservationTermCfg(func=values, history_duration=0.1)
    other: ObservationTermCfg | None = None


def make_manager(
    duration: float = 0.1,
    dt: float = 0.02,
    *,
    flatten: bool = True,
    concatenate: bool = True,
    dtype: torch.dtype = torch.float32,
) -> tuple[ObservationManager, HistoryEnv]:
    env = HistoryEnv(dt)
    env.value = env.value.to(dtype=dtype)
    group = HistoryGroup(concatenate_terms=concatenate)
    group.value.history_duration = duration
    group.value.flatten_history_dim = flatten
    return ObservationManager({"policy": group}, cast(ManagerBasedEnv, env)), env


def policy(manager: ObservationManager, *, update: bool = False) -> torch.Tensor:
    result = manager.compute(update_history=update)["policy"]
    assert isinstance(result, torch.Tensor)
    return result


@pytest.mark.parametrize("dt,count", [(0.02, 6), (0.01, 11), (0.03, 5), (0.2, 2)])
def test_duration_covers_requested_seconds_including_current(dt: float, count: int):
    manager, env = make_manager(dt=dt)
    result = policy(manager, update=True)
    for index in range(1, count + 3):
        env.sim.timestamp = index * dt
        env.value.fill_(index)
        result = policy(manager, update=True)
    expected = torch.arange(3, count + 3, dtype=torch.float32).repeat_interleave(2).reshape(1, -1)
    torch.testing.assert_close(result, expected)
    assert manager.group_obs_history_length == {"policy": {"value": count}}
    assert (count - 1) * dt >= 0.1 - 1e-12
    assert (count - 2) * dt < 0.1
    assert manager.space["policy"].shape == (2 * count,)


def test_reads_probes_logging_and_early_queries_do_not_record_or_resample():
    manager, env = make_manager()
    # Construction's shape probe and a pre-start read must not enter real history.
    policy(manager)
    env.value.fill_(1)
    policy(manager, update=True)
    calls = env.calls
    env.value.fill_(999)
    for time in (0.0, 0.005, 0.019):
        env.sim.timestamp = time
        assert torch.all(policy(manager, update=True) == 1)
        assert torch.all(policy(manager) == 1)
    assert manager.get_active_iterable_terms() == [("policy-value", [1.0, 1.0])]
    assert env.calls == calls
    env.sim.timestamp = 0.02
    env.value.fill_(2)
    result = policy(manager, update=True).reshape(6, 2)
    assert torch.all(result[:-1] == 1)
    assert torch.all(result[-1] == 2)


def test_reset_clears_history_and_clock_and_refills_with_new_episode():
    manager, env = make_manager()
    policy(manager, update=True)
    env.sim.timestamp = 3.0
    env.value.fill_(3)
    policy(manager, update=True)
    manager.reset()
    env.sim.timestamp = 0.0
    env.value.fill_(4)
    manager.get_active_iterable_terms()
    env.value.fill_(7)
    assert torch.all(policy(manager, update=True) == 7)


def test_clock_rewind_requires_reset_and_nonfinite_clock_is_rejected():
    manager, env = make_manager()
    env.sim.timestamp = 1.0
    policy(manager, update=True)
    env.sim.timestamp = 0.0
    with pytest.raises(ValueError, match="reset the observation manager"):
        policy(manager, update=True)
    env.sim.timestamp = float("nan")
    with pytest.raises(ValueError, match="finite simulation timestamp"):
        policy(manager, update=True)


def test_missing_sampling_events_do_not_manufacture_intermediate_measurements():
    manager, env = make_manager(duration=0.04)
    env.value.fill_(1)
    policy(manager, update=True)
    env.sim.timestamp = 0.2
    env.value.fill_(2)
    result = policy(manager, update=True)
    torch.testing.assert_close(result, torch.tensor([[1.0, 1.0, 1.0, 1.0, 2.0, 2.0]]))


def test_history_owns_storage_preserves_dtype_and_detaches_autograd():
    manager, env = make_manager(duration=0.02, dtype=torch.float64)
    env.value = torch.tensor([[1.0, 2.0]], dtype=torch.float64, requires_grad=True)
    first = policy(manager, update=True)
    assert first.dtype == torch.float64
    assert first.device == env.value.device
    assert first.requires_grad is False
    assert manager.space["policy"].contains(first[0].numpy())
    first.fill_(-1)
    env.sim.timestamp = 0.02
    env.value = torch.tensor([[3.0, 4.0]], dtype=torch.float64)
    second = policy(manager, update=True)
    torch.testing.assert_close(second, torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64))
    env.value.fill_(100)
    assert torch.equal(policy(manager), second)
    for index in range(2, 8):
        env.sim.timestamp = index * 0.02
        policy(manager, update=True)
    torch.testing.assert_close(second, torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64))


def test_noise_is_sampled_once_and_retained_in_historical_values():
    counter = [0]

    def numbered_noise(data: torch.Tensor, cfg: NoiseCfg) -> torch.Tensor:
        counter[0] += 1
        return data + counter[0]

    env = HistoryEnv()
    env.value.zero_()
    group = HistoryGroup(enable_corruption=True)
    group.value.noise = NoiseCfg(func=numbered_noise)
    manager = ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))
    policy(manager, update=True)
    policy(manager)
    policy(manager, update=True)
    assert counter == [1]
    env.sim.timestamp = 0.02
    result = policy(manager, update=True).reshape(6, 2)
    assert torch.all(result[:-1] == 1)
    assert torch.all(result[-1] == 2)


def test_group_override_does_not_double_stack_and_flat_order_is_by_term():
    env = HistoryEnv()
    env.value = torch.tensor([[1.0]])
    group = HistoryGroup(history_duration=0.02)
    group.other = ObservationTermCfg(func=values, params={"offset": 10.0}, history_duration=0.5)
    manager = ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))
    policy(manager, update=True)
    env.sim.timestamp = 0.02
    env.value.fill_(2)
    torch.testing.assert_close(policy(manager, update=True), torch.tensor([[1.0, 2.0, 11.0, 12.0]]))
    assert manager.group_obs_history_length["policy"] == {"value": 2, "other": 2}
    assert group.value.history_duration == 0.1  # Manager copies the caller's configuration.
    assert group.other.history_duration == 0.5


def test_group_zero_disables_history_and_keeps_current_recomputation():
    env = HistoryEnv()
    group = HistoryGroup(history_duration=0.0)
    manager = ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))
    policy(manager, update=True)
    env.value.fill_(9)
    torch.testing.assert_close(policy(manager), env.value)
    assert manager.group_obs_history_length["policy"]["value"] == 0


def test_mixed_terms_and_history_buffers_are_independent():
    env = HistoryEnv()
    group = HistoryGroup()
    group.other = ObservationTermCfg(func=values, params={"offset": 100.0})
    critic = HistoryGroup(history_duration=0.02)
    critic.value.params = {"offset": 20.0}
    manager = ObservationManager({"policy": group, "critic": critic}, cast(ManagerBasedEnv, env))
    policy(manager, update=True)
    env.value.fill_(2)
    result = policy(manager)
    assert torch.equal(result[0, :2], torch.tensor([0.0, 10.0]))
    assert torch.equal(result[0, -2:], torch.tensor([102.0, 102.0]))
    observed = manager.compute()
    torch.testing.assert_close(observed["critic"], torch.tensor([[20.0, 30.0, 20.0, 30.0]]))
    env.sim.timestamp = 0.02
    observed = manager.compute(update_history=True)
    torch.testing.assert_close(observed["critic"], torch.tensor([[20.0, 30.0, 22.0, 22.0]]))
    torch.testing.assert_close(observed["policy"], torch.tensor([[0.0, 10.0] * 5 + [2.0, 2.0, 102.0, 102.0]]))
    other, other_env = make_manager()
    other_env.value.fill_(8)
    assert torch.all(policy(other, update=True) == 8)
    assert torch.equal(policy(manager)[0, :2], torch.tensor([0.0, 10.0]))


@pytest.mark.parametrize("concatenate", [False, True])
def test_stacked_history_and_declared_spaces(concatenate: bool):
    env = HistoryEnv()
    group = HistoryGroup(history_duration=0.04, flatten_history_dim=False, concatenate_terms=concatenate)
    group.other = ObservationTermCfg(func=values, params={"offset": 100.0})
    manager = ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))
    manager.compute(update_history=True)
    env.sim.timestamp = 0.02
    env.value.add_(1)
    observations = manager.compute(update_history=True)
    result = observations["policy"]
    if concatenate:
        assert isinstance(result, torch.Tensor)
        torch.testing.assert_close(
            result, torch.tensor([[[0.0, 10.0, 100.0, 110.0], [0.0, 10.0, 100.0, 110.0], [1.0, 11.0, 101.0, 111.0]]])
        )
        assert manager.space["policy"].contains(result[0].numpy())
    else:
        assert isinstance(result, dict)
        torch.testing.assert_close(result["value"], torch.tensor([[[0.0, 10.0], [0.0, 10.0], [1.0, 11.0]]]))
        torch.testing.assert_close(result["other"], torch.tensor([[[100.0, 110.0], [100.0, 110.0], [101.0, 111.0]]]))
        assert manager.space["policy"].contains({name: data.numpy() for name, data in result.items()})
    assert manager.group_obs_term_dim["policy"] == [(1, 3, 2), (1, 3, 2)]


def test_dictionary_image_history_keeps_feature_axes():
    env = HistoryEnv()
    # Construct with the image shape so space inference also sees the production shape.
    env.value = torch.arange(12, dtype=torch.uint8).reshape(1, 1, 3, 4)
    group = HistoryGroup(concatenate_terms=False)
    group.value.flatten_history_dim = False
    manager = ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))
    result = manager.compute(update_history=True)["policy"]
    assert isinstance(result, dict)
    assert result["value"].shape == (1, 6, 1, 3, 4)
    torch.testing.assert_close(result["value"][0, -1], env.value[0])
    assert manager.space["policy"].contains({"value": result["value"].numpy()})


@pytest.mark.parametrize("change", ["shape", "dtype"])
def test_history_rejects_changes_to_inferred_tensor_contract(change: str):
    manager, env = make_manager()
    policy(manager, update=True)
    env.sim.timestamp = 0.02
    env.value = torch.zeros((1, 1)) if change == "shape" else env.value.double()
    with pytest.raises(ValueError, match="construction-time shape, dtype and device"):
        policy(manager, update=True)


def test_incompatible_stacked_and_current_concatenation_fails_early():
    env = HistoryEnv()
    group = HistoryGroup()
    group.value.flatten_history_dim = False
    group.other = ObservationTermCfg(func=values)
    with pytest.raises(ValueError, match="incompatible history shapes"):
        ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))


@pytest.mark.parametrize("duration", [-0.01, float("nan"), float("inf"), True])
def test_invalid_durations(duration: float):
    with pytest.raises(ValueError, match="history_duration"):
        make_manager(duration=duration)


@pytest.mark.parametrize("dt", [0.0, float("nan")])
def test_invalid_sampling_intervals(dt: float):
    with pytest.raises(ValueError, match="step_dt"):
        make_manager(dt=dt)


def test_near_integer_duration_ratio_does_not_add_an_extra_sample():
    manager, _ = make_manager(duration=0.07, dt=0.01)
    assert manager.group_obs_history_length["policy"]["value"] == 8


def test_control_steps_at_large_timestamps_tolerate_clock_roundoff():
    manager, env = make_manager(duration=0.002, dt=0.002)
    # About 28 hours of accumulated simulation time with a 2 ms control step.
    env.sim.timestamp = 1e5
    env.value.fill_(1)
    policy(manager, update=True)
    env.sim.timestamp += 0.002
    env.value.fill_(2)
    torch.testing.assert_close(policy(manager, update=True), torch.tensor([[1.0, 1.0, 2.0, 2.0]]))


@pytest.mark.parametrize("shape", [(2,), (2, 3)])
def test_enabled_history_rejects_ambiguous_term_shapes(shape: tuple[int, ...]):
    env = HistoryEnv()
    env.value = torch.zeros(shape)
    with pytest.raises(ValueError, match="must return"):
        ObservationManager({"policy": HistoryGroup()}, cast(ManagerBasedEnv, env))


def test_history_configuration_survives_yaml_and_config_restore():
    group = HistoryGroup(history_duration=0.1, flatten_history_dim=False)
    saved = yaml.safe_load(yaml.safe_dump(group.to_dict()))
    restored = HistoryGroup()
    restored.from_dict(saved)
    env = HistoryEnv()
    manager = ObservationManager({"policy": restored}, cast(ManagerBasedEnv, env))
    assert restored.history_duration == 0.1
    assert restored.flatten_history_dim is False
    assert policy(manager, update=True).shape == (1, 6, 2)


class CountingObservation(ManagerTermBase):
    def __init__(self, cfg: object, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.count = 0

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        self.count += 1
        return torch.tensor([[float(self.count)]])

    def reset(self) -> None:
        self.count = 0


def test_stateful_term_shape_probe_and_episode_reset():
    env = HistoryEnv()
    group = HistoryGroup()
    group.value.func = cast(Callable[..., torch.Tensor], CountingObservation)
    manager = ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))
    assert torch.all(policy(manager, update=True) == 1)
    env.sim.timestamp = 0.02
    assert policy(manager, update=True)[0, -1] == 2
    manager.reset()
    assert torch.all(policy(manager, update=True) == 1)


def test_sb3_wrapper_flattens_stacked_history_in_order():
    from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper

    manager, source = make_manager(duration=0.02, flatten=False)
    manager.compute(update_history=True)
    source.sim.timestamp = 0.02
    source.value.fill_(2)
    env = gym.Env()
    env.observation_space = manager.space
    wrapper = EpisodeStatsWrapper(env)
    converted = wrapper.observation(manager.compute(update_history=True))
    assert isinstance(converted, np.ndarray)
    np.testing.assert_array_equal(converted, [0.0, 10.0, 2.0, 2.0])
    assert wrapper.observation_space.contains(converted)


def test_saferl_wrapper_flattens_stacked_history_in_order():
    from agxcave.agxrl.saferl.wrappers import EpisodeStatsWrapper

    manager, source = make_manager(duration=0.02, flatten=False)
    manager.compute(update_history=True)
    source.sim.timestamp = 0.02
    source.value.fill_(2)
    env = gym.Env()
    env.observation_space = manager.space
    wrapper = EpisodeStatsWrapper(env)
    converted = wrapper.observation(manager.compute(update_history=True))
    assert isinstance(converted, torch.Tensor)
    torch.testing.assert_close(converted, torch.tensor([0.0, 10.0, 2.0, 2.0]))
    assert wrapper.observation_space.contains(converted.numpy())


class FeatureEnv(gym.Env):
    def __init__(self, manager: ObservationManager):
        super().__init__()
        self.observation_manager = manager
        self.observation_space = manager.space
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.action_manager = SimpleNamespace(active_terms=["action"], action_term_dim=[1], total_action_dim=1)


def test_lerobot_flat_history_feature_names_and_values_agree():
    from agxcave.agxrl.lerobot.dataset_utils import get_features_from_env, prepare_obs_for_lerobot

    manager, env = make_manager(duration=0.02)
    features = get_features_from_env(FeatureEnv(manager))
    observations = manager.compute(update_history=True)
    env.sim.timestamp = 0.02
    env.value.fill_(2)
    observations = manager.compute(update_history=True)
    assert features["observation.policy"]["shape"] == (4,)
    assert features["observation.policy"]["names"] == ["value_0", "value_1", "value_2", "value_3"]
    converted = prepare_obs_for_lerobot(observations, features)
    assert [converted[f"value_{i}"].item() for i in range(4)] == [0, 10, 2, 2]


@pytest.mark.parametrize("flatten,concatenate", [(False, True), (True, False)])
def test_lerobot_rejects_unsupported_history_feature_layout(flatten: bool, concatenate: bool):
    from agxcave.agxrl.lerobot.dataset_utils import get_features_from_env

    manager, _ = make_manager(flatten=flatten, concatenate=concatenate)
    with pytest.raises(NotImplementedError, match="flattened, concatenated"):
        get_features_from_env(FeatureEnv(manager))


def test_direct_policy_consumer_samples_once_per_simulation_interval():
    from agxcave.agxrl.lerobot.policy_control_utils import _PolicyObsWrapper

    manager, env = make_manager(duration=0.02)
    wrapper = _PolicyObsWrapper(FeatureEnv(manager), manager)
    first = wrapper.compute_policy_obs()
    np.testing.assert_array_equal(first, [0, 10, 0, 10])
    env.value.fill_(2)
    np.testing.assert_array_equal(wrapper.compute_policy_obs(), first)
    env.sim.timestamp = 0.02
    np.testing.assert_array_equal(wrapper.compute_policy_obs(), [0, 10, 2, 2])


def test_policy_action_reset_clears_its_separate_observation_history():
    from stable_baselines3.common.base_class import BaseAlgorithm

    from agxcave.agxrl.lerobot.policy_control_utils import _PolicyAction, _PolicyObsWrapper

    seen: list[np.ndarray] = []

    class Model:
        def predict(self, observations: np.ndarray, *, deterministic: bool) -> tuple[np.ndarray, None]:
            seen.append(observations.copy())
            return np.zeros(1, dtype=np.float32), None

    manager, env = make_manager(duration=0.02)
    wrapper = _PolicyObsWrapper(FeatureEnv(manager), manager)
    action = _PolicyAction(cast(BaseAlgorithm, Model()), wrapper, None, True)
    env.value.fill_(1)
    action(None)
    env.sim.timestamp = 0.02
    env.value.fill_(2)
    action(None)
    np.testing.assert_array_equal(seen[-1], [1, 1, 2, 2])
    # The collection environment can reset physical state without rewinding time;
    # this separate manager must be reset through its explicit policy callback.
    action.reset()
    env.value.fill_(7)
    action(None)
    np.testing.assert_array_equal(seen[-1], [7, 7, 7, 7])


def simulation_time(env: ManagerBasedEnv) -> torch.Tensor:
    return torch.tensor([[env.sim.getTimeStamp()]], dtype=torch.float32)


def test_native_environment_samples_after_decimation_and_resets_history():
    import agxcave.agxtasks  # noqa: F401  # Registers the task before configuration lookup.
    from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

    cfg = parse_env_cfg("agxcave/Lift-Cube-Franka-v0", headless=True, render_interval=0)
    group = HistoryGroup(history_duration=0.04)
    group.value.func = simulation_time
    cfg.observations = {"policy": group}
    cfg.sim.dt = 0.01
    cfg.decimation = 2
    env = ManagerBasedEnv(cfg)
    try:
        initial = cast(dict[str, torch.Tensor], env.reset()[0])
        initial_time = env.sim.getTimeStamp()
        torch.testing.assert_close(initial["policy"], torch.full((1, 3), initial_time))
        observation = initial
        action_space = cast(gym.spaces.Box, env.action_space)
        for index in range(1, 5):
            observation = cast(dict[str, torch.Tensor], env.step(np.zeros(action_space.shape, dtype=np.float32))[0])
        expected = torch.tensor([[initial_time + i * env.step_dt for i in (2, 3, 4)]])
        torch.testing.assert_close(observation["policy"], expected)
        # A manual physics step alone returns cached observations. Explicit reads
        # cannot add a sample until a complete configured control interval passes.
        env.step(None)
        torch.testing.assert_close(env.observation_manager.compute(update_history=True)["policy"], expected)
        env.step(None)
        updated = env.observation_manager.compute(update_history=True)["policy"]
        assert isinstance(updated, torch.Tensor)
        assert updated[0, -1].item() == pytest.approx(env.sim.getTimeStamp())
        reset, _ = env.reset()
        torch.testing.assert_close(reset["policy"], torch.full((1, 3), env.sim.getTimeStamp()))
    finally:
        env.close()
