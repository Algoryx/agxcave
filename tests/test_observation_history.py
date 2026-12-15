from types import SimpleNamespace
from typing import Callable, cast
from unittest.mock import PropertyMock, patch

import gymnasium as gym
import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("agx")

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import ObservationGroupCfg, ObservationTermCfg
from agxcave.agxenvs.managers.observation_manager import ObservationHistory, ObservationManager, _ObservationTerm
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.noise import NoiseCfg

from camera_output_utils import CameraOutput


def values(env: SimpleNamespace, offset: float = 0.0) -> torch.Tensor:
    return env.value if offset == 0 else env.value + offset


@configclass
class HistoryGroup(ObservationGroupCfg):
    value: ObservationTermCfg = ObservationTermCfg(func=values, num_steps=3)
    other: ObservationTermCfg | None = None


def make_manager(*, num_steps=3, flatten=True, concatenate=True):
    env = SimpleNamespace(value=torch.tensor([[1.0, 2.0]]), device="cpu", scene=None)
    group = HistoryGroup(concatenate_terms=concatenate)
    group.value.num_steps = num_steps
    group.value.flatten_history = flatten
    return ObservationManager({"policy": group}, cast(ManagerBasedEnv, env)), env


@pytest.mark.parametrize(
    "num_steps,flatten_history,expected_steps,expected_shapes",
    [
        (None, None, (2, 3), ((1, 4), (1, 3, 2))),
        (4, None, (4, 4), ((1, 8), (1, 4, 2))),
        (None, True, (2, 3), ((1, 4), (1, 6))),
        (None, False, (2, 3), ((1, 2, 2), (1, 3, 2))),
        (1, None, (1, 1), ((1, 2), (1, 2))),
    ],
)
def test_group_history_settings_override_independently_without_mutating_caller(
    num_steps, flatten_history, expected_steps, expected_shapes
):
    env = SimpleNamespace(value=torch.tensor([[1.0, 2.0]]), device="cpu", scene=None)
    group = HistoryGroup(concatenate_terms=False, num_steps=num_steps, flatten_history=flatten_history)
    group.value.num_steps = 2
    group.other = ObservationTermCfg(func=values, params={"offset": 10.0}, num_steps=3, flatten_history=False)
    original = group.to_dict()
    manager = ObservationManager({"policy": group, "critic": HistoryGroup()}, cast(ManagerBasedEnv, env))
    assert manager.group_obs_history_length["policy"] == {"value": expected_steps[0], "other": expected_steps[1]}
    assert manager.group_obs_history_length["critic"] == {"value": 3}
    assert manager.group_obs_term_dim["policy"] == list(expected_shapes)
    env.value.add_(2)
    result = cast(dict[str, torch.Tensor], manager.compute()["policy"])
    assert list(result) == ["value", "other"]
    space = cast(gym.spaces.Dict, manager.space["policy"])
    for (name, tensor), shape in zip(result.items(), expected_shapes):
        assert tuple(tensor.shape) == shape
        assert space[name].shape == shape[1:]
        assert space[name].contains(tensor[0].numpy())
    torch.testing.assert_close(result["value"].reshape(-1, 2)[-1], torch.tensor([3.0, 4.0]))
    torch.testing.assert_close(result["other"].reshape(-1, 2)[-1], torch.tensor([13.0, 14.0]))
    assert group.to_dict() == original


@pytest.mark.parametrize("flatten", [True, False])
def test_group_history_overrides_explicit_terms_before_validation_and_concatenation(flatten):
    env = SimpleNamespace(value=torch.tensor([[1.0, 2.0]]), device="cpu", scene=None)
    group = HistoryGroup(num_steps=2, flatten_history=flatten)
    group.value.num_steps = 0  # A valid group override replaces this otherwise invalid length.
    group.value.flatten_history = not flatten
    group.other = ObservationTermCfg(func=values, params={"offset": 10.0}, num_steps=3, flatten_history=not flatten)
    original = group.to_dict()
    manager = ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))
    env.value.add_(2)
    result = manager.compute()["policy"]
    expected = (
        torch.tensor([[1.0, 2.0, 3.0, 4.0, 11.0, 12.0, 13.0, 14.0]])
        if flatten
        else torch.tensor([[[1.0, 2.0, 11.0, 12.0], [3.0, 4.0, 13.0, 14.0]]])
    )
    assert isinstance(result, torch.Tensor)
    torch.testing.assert_close(result, expected)
    assert manager.group_obs_history_length["policy"] == {"value": 2, "other": 2}
    assert manager.space["policy"].shape == expected.shape[1:]
    assert manager.space["policy"].contains(result[0].numpy())
    assert group.to_dict() == original


@pytest.mark.parametrize("group_steps,term_steps", [(-1, 3), (0, 3), (None, 0)])
def test_group_history_rejects_invalid_resolved_lengths(group_steps, term_steps):
    env = SimpleNamespace(value=torch.ones(1, 2), device="cpu", scene=None)
    group = HistoryGroup(num_steps=group_steps)
    group.value.num_steps = term_steps
    with pytest.raises(ValueError, match="num_steps must be >= 1"):
        ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))


def test_group_history_settings_restore_from_yaml_and_reset_to_none():
    source = HistoryGroup(num_steps=4, flatten_history=False)
    restored = HistoryGroup()
    restored.from_dict(yaml.safe_load(yaml.safe_dump(source.to_dict())))
    env = SimpleNamespace(value=torch.ones(1, 2), device="cpu", scene=None)
    manager = ObservationManager({"policy": restored}, cast(ManagerBasedEnv, env))
    assert manager.group_obs_term_dim["policy"] == [(1, 4, 2)]
    restored.from_dict({"num_steps": None, "flatten_history": None})
    default_manager = ObservationManager({"policy": restored}, cast(ManagerBasedEnv, env))
    assert default_manager.group_obs_term_dim["policy"] == [(1, 6)]
    assert manager.group_obs_term_dim["policy"] == [(1, 4, 2)]
    restored.from_dict({"num_steps": 1, "flatten_history": True})
    assert restored.num_steps == 1
    assert restored.flatten_history is True


@pytest.fixture(params=["rgb", "depth"])
def builtin_camera(request):
    from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
    from agxcave.agxenvs.mdp.observations import camera_depth, camera_rgb
    from agxcave.agxenvs.sensors import CameraSensor, CameraSensorCfg

    depth = request.param == "depth"
    shape = (2, 4) if depth else (2, 4, 3)
    image = np.arange(np.prod(shape), dtype=np.float32 if depth else np.uint8).reshape(shape)
    sensor = CameraSensor(CameraSensorCfg(width=4, height=2, depth_camera=depth))
    output = CameraOutput(image)
    sensor._output = output
    env = SimpleNamespace(scene=SimpleNamespace(assets={}, sensors={"camera": sensor}), device="cpu")
    term = ObservationTermCfg(
        func=camera_depth if depth else camera_rgb, params={"camera_cfg": SceneEntityCfg(name="camera")}
    )
    expected_hwc = image[..., None] if depth else image.astype(np.float32) / 255
    try:
        yield env, sensor, output, term, expected_hwc
    finally:
        sensor.close()


@pytest.mark.parametrize("flatten", [True, False])
def test_history_initialization_fifo_reset_and_owned_samples(flatten):
    history = ObservationHistory(3, flatten)
    sample = torch.tensor([[1.0, 2.0]], requires_grad=True)
    history.reset(sample)
    torch.testing.assert_close(history.data.reshape(3, 2), sample.detach().repeat(3, 1))
    for value in (3.0, 4.0, 5.0):
        sample = torch.full((1, 2), value, requires_grad=True)
        history.append(sample)
        with torch.no_grad():
            sample.fill_(99)
    result = history.data
    assert result.shape == ((1, 6) if flatten else (1, 3, 2))
    assert not result.requires_grad
    torch.testing.assert_close(result.reshape(3, 2), torch.tensor([[3.0, 3.0], [4.0, 4.0], [5.0, 5.0]]))
    history.reset(torch.tensor([[7.0, 8.0]]))
    torch.testing.assert_close(history.data.reshape(3, 2), torch.tensor([[7.0, 8.0]]).repeat(3, 1))


@pytest.mark.parametrize("flatten", [True, False])
def test_one_step_preserves_original_shape(flatten):
    sample = torch.arange(12.0).reshape(3, 2, 2)
    history = ObservationHistory(num_steps=1, flatten=flatten)
    history.reset(sample)
    sample.fill_(99)
    torch.testing.assert_close(history.data, torch.arange(12.0).reshape(3, 2, 2))
    history.append(torch.zeros_like(sample))
    assert history.data.shape == sample.shape
    assert not history.data.any()


@pytest.mark.parametrize("num_steps", [1, 3])
@pytest.mark.parametrize("flatten", [True, False])
def test_history_data_does_not_alias_stored_samples(num_steps, flatten):
    history = ObservationHistory(num_steps, flatten)
    history.reset(torch.tensor([[1.0, 2.0]]))
    history.append(torch.tensor([[3.0, 4.0]]))
    expected = history.data.clone()
    returned = history.data
    returned.fill_(-1)
    torch.testing.assert_close(history.data, expected)
    latest = history.latest
    torch.testing.assert_close(latest, torch.tensor([[3.0, 4.0]]))
    latest.fill_(-2)
    torch.testing.assert_close(history.latest, torch.tensor([[3.0, 4.0]]))
    torch.testing.assert_close(history.data, expected)


@pytest.mark.parametrize("sample_shape", [(1, 2), (1, 3, 2, 4)], ids=["vector", "image"])
@pytest.mark.parametrize("num_steps,flatten", [(1, True), (3, False), (3, True)])
def test_term_factory_infers_shape_without_assembling_history(sample_shape, num_steps, flatten):
    env = SimpleNamespace(value=torch.zeros(sample_shape))
    cfg = ObservationTermCfg(func=values, num_steps=num_steps, flatten_history=flatten)
    with patch.object(
        ObservationHistory,
        "data",
        new_callable=PropertyMock,
        side_effect=AssertionError("Factory must not assemble history to infer its shape"),
    ):
        term = _ObservationTerm.create(cfg, cast(ManagerBasedEnv, env))
    assert term.shape == tuple(term.history.data.shape)


@pytest.mark.parametrize("num_steps", [-1, 0])
def test_history_rejects_invalid_length(num_steps):
    with pytest.raises(ValueError, match="num_steps must be >= 1"):
        ObservationHistory(num_steps)


@pytest.mark.parametrize("num_steps", [-1, 0, 3])
def test_manager_handles_preconstructed_stateful_terms(num_steps):
    env = SimpleNamespace(device="cpu", scene=None)
    cfg = ObservationTermCfg(func=values, num_steps=num_steps)
    cfg.func = cast(Callable[..., torch.Tensor], CountingObservation(cfg, cast(ManagerBasedEnv, env)))
    group = HistoryGroup(value=cfg)

    if num_steps < 1:
        with pytest.raises(ValueError, match="num_steps must be >= 1"):
            ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))
        return

    manager = ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))
    torch.testing.assert_close(manager.observations["policy"], torch.tensor([[1.0, 1.0, 1.0]]))
    torch.testing.assert_close(manager.compute()["policy"], torch.tensor([[1.0, 1.0, 2.0]]))
    manager.reset()
    torch.testing.assert_close(manager.observations["policy"], torch.tensor([[1.0, 1.0, 1.0]]))


@pytest.mark.parametrize("flatten", [True, False])
@pytest.mark.parametrize("concatenate", [True, False])
def test_manager_initialization_updates_layout_spaces_and_cached_reads(flatten, concatenate):
    env = SimpleNamespace(value=torch.tensor([[1.0, 2.0]]), device="cpu", scene=None)
    group = HistoryGroup(concatenate_terms=concatenate)
    group.value.flatten_history = flatten
    group.other = ObservationTermCfg(func=values, params={"offset": 10.0}, num_steps=3, flatten_history=flatten)
    manager = ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))
    initial = manager.observations
    assert manager.group_obs_history_length == {"policy": {"value": 3, "other": 3}}
    env.value.fill_(3)
    # Reading cached observations and HUD terms must not append or evaluate terms.
    assert manager.observations is initial
    assert manager.get_active_iterable_terms() == [("policy-value", [1.0, 2.0]), ("policy-other", [11.0, 12.0])]
    result = manager.compute()["policy"]
    expected = torch.tensor([[[1.0, 2.0], [1.0, 2.0], [3.0, 3.0]]])
    other = expected + 10
    if flatten:
        expected, other = expected.flatten(1), other.flatten(1)
    term_shape = (1, 6) if flatten else (1, 3, 2)
    assert manager.group_obs_term_dim["policy"] == [term_shape, term_shape]
    if concatenate:
        assert isinstance(result, torch.Tensor)
        torch.testing.assert_close(result, torch.cat((expected, other), dim=-1))
        assert manager.group_obs_dim["policy"] == ((12,) if flatten else (3, 4))
        assert manager.space["policy"].contains(result[0].numpy())
    else:
        assert isinstance(result, dict)
        torch.testing.assert_close(result["value"], expected)
        torch.testing.assert_close(result["other"], other)
        assert manager.space["policy"].contains({name: data[0].numpy() for name, data in result.items()})


def test_flat_history_and_current_terms_can_be_concatenated():
    env = SimpleNamespace(value=torch.tensor([[1.0]]), device="cpu", scene=None)
    group = HistoryGroup()
    group.other = ObservationTermCfg(func=values, params={"offset": 10.0})
    manager = ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))
    env.value.fill_(2)
    torch.testing.assert_close(manager.compute()["policy"], torch.tensor([[1.0, 1.0, 2.0, 12.0]]))
    assert manager.space["policy"].shape == (4,)


@pytest.mark.parametrize("other_steps", [1, 2])
def test_incompatible_stacked_shapes_rejected_during_preparation(other_steps):
    group = HistoryGroup()
    group.value.flatten_history = False
    group.other = ObservationTermCfg(func=values, num_steps=other_steps, flatten_history=False)
    env = SimpleNamespace(value=torch.ones(1, 2), device="cpu", scene=None)
    with pytest.raises(ValueError, match="incompatible observation shapes"):
        ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))


def test_dictionary_image_history_preserves_feature_axes_and_dtype():
    env = SimpleNamespace(value=torch.arange(12, dtype=torch.uint8).reshape(1, 1, 3, 4), device="cpu", scene=None)
    group = HistoryGroup(concatenate_terms=False)
    group.value.flatten_history = False
    manager = ObservationManager({"camera": group}, cast(ManagerBasedEnv, env))
    camera = manager.observations["camera"]
    assert isinstance(camera, dict)
    result = camera["value"]
    assert result.shape == (1, 3, 1, 3, 4)
    assert result.dtype == torch.uint8
    assert manager.space["camera"].contains({"value": result[0].numpy()})


@pytest.mark.parametrize("flatten", [False, True])
def test_builtin_cameras_through_manager_with_history(builtin_camera, flatten):
    env, sensor, camera, term, expected_hwc = builtin_camera
    term.num_steps = 3
    term.flatten_history = flatten
    group = HistoryGroup(concatenate_terms=False, value=term)
    manager = ObservationManager({"images": group}, cast(ManagerBasedEnv, env))
    sample = torch.from_numpy(expected_hwc).permute(2, 0, 1).unsqueeze(0)
    expected = sample.unsqueeze(1).repeat(1, 3, 1, 1, 1)
    image_obs = cast(dict[str, torch.Tensor], manager.observations["images"])["value"]
    torch.testing.assert_close(image_obs, expected.flatten(1) if flatten else expected)

    # A fresh frame must advance time rather than stack along the channel axis.
    camera.image = camera.image + 5
    sensor.update(0.01)
    image_obs = cast(dict[str, torch.Tensor], manager.compute()["images"])["value"]
    expected[:, -1] += 5 if sample.shape[1] == 1 else 5 / 255
    expected = expected.flatten(1) if flatten else expected
    torch.testing.assert_close(image_obs, expected)
    assert manager.group_obs_term_dim["images"] == [tuple(expected.shape)]
    image_space = cast(gym.spaces.Dict, manager.space["images"])["value"]
    assert image_space.shape == expected.shape[1:]
    assert image_space.contains(image_obs[0].numpy())


class CountingObservation(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.count = 0

    def __call__(self, env):
        self.count += 1
        return torch.tensor([[float(self.count)]])

    def reset(self):
        self.count = 0


def test_stateful_reset_and_noise_use_one_processed_sample_per_update():
    calls = []

    def noise(data, cfg):
        calls.append(1)
        return data + 10

    group = HistoryGroup(enable_corruption=True)
    group.value.func = cast(Callable[..., torch.Tensor], CountingObservation)
    group.value.noise = NoiseCfg(func=noise)
    env = SimpleNamespace(device="cpu", scene=None)
    manager = ObservationManager({"policy": group}, cast(ManagerBasedEnv, env))
    torch.testing.assert_close(manager.observations["policy"], torch.tensor([[11.0, 11.0, 11.0]]))
    assert len(calls) == 1
    torch.testing.assert_close(manager.compute()["policy"], torch.tensor([[11.0, 11.0, 12.0]]))
    assert len(calls) == 2
    cached = manager.observations
    for _ in range(2):
        assert manager.get_active_iterable_terms() == [("policy-value", [12.0])]
    assert manager.observations is cached
    assert len(calls) == 2
    # The next update exposes any accidental history advancement during logging.
    torch.testing.assert_close(manager.compute()["policy"], torch.tensor([[11.0, 12.0, 13.0]]))
    manager.reset()
    torch.testing.assert_close(manager.observations["policy"], torch.tensor([[11.0, 11.0, 11.0]]))
    assert len(calls) == 4
    torch.testing.assert_close(manager.compute()["policy"], torch.tensor([[11.0, 11.0, 12.0]]))


def test_initialization_samples_once_and_reset_clears_all_states_before_sampling():
    class SharedResetObservation(ManagerTermBase):
        def __call__(self, env, label):
            env.calls.append(f"compute:{label}")
            return torch.tensor([[float(env.pending_resets)]], dtype=torch.float64)

        def reset(self):
            env = cast(SimpleNamespace, self._env)
            env.calls.append("reset")
            env.pending_resets -= 1

    env = SimpleNamespace(device="cpu", scene=None, calls=[], pending_resets=2)
    groups = {
        name: HistoryGroup(
            value=ObservationTermCfg(
                func=cast(Callable[..., torch.Tensor], SharedResetObservation), params={"label": name}, num_steps=steps
            )
        )
        for name, steps in (("policy", 2), ("critic", 1))
    }
    manager = ObservationManager(groups, cast(ManagerBasedEnv, env))
    assert manager.active_terms == {"policy": ["value"], "critic": ["value"]}
    assert manager.group_obs_term_dim == {"policy": [(1, 2)], "critic": [(1, 1)]}
    assert manager.space["policy"].dtype == np.float64
    str(manager)
    assert env.calls == ["compute:policy", "compute:critic"]
    env.calls.clear()
    manager.reset()
    assert env.calls == ["reset", "reset", "compute:policy", "compute:critic"]
    for result in manager.observations.values():
        assert isinstance(result, torch.Tensor)
        assert not result.any()


def test_history_configuration_survives_yaml_and_restore():
    group = HistoryGroup()
    group.value.num_steps = 5
    group.value.flatten_history = False
    saved = yaml.safe_load(yaml.safe_dump(group.to_dict()))
    restored = HistoryGroup()
    restored.from_dict(saved)
    assert restored.value.num_steps == 5
    assert restored.value.flatten_history is False


@pytest.mark.parametrize("backend", ["sb3", "saferl"])
def test_policy_wrappers_flatten_stacked_history_in_order(backend):
    from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper as SB3Wrapper
    from agxcave.agxrl.saferl.wrappers import EpisodeStatsWrapper as SafeRLWrapper

    manager, env = make_manager(num_steps=2, flatten=False)
    source = gym.Env()
    source.observation_space = manager.space
    wrapper = (SB3Wrapper if backend == "sb3" else SafeRLWrapper)(source)
    env.value.fill_(3)
    converted = wrapper.observation(manager.compute())
    actual = converted.numpy() if isinstance(converted, torch.Tensor) else converted
    np.testing.assert_array_equal(actual, [1.0, 2.0, 3.0, 3.0])
    assert wrapper.observation_space.contains(actual)


class FeatureEnv(gym.Env):
    def __init__(self, manager):
        super().__init__()
        self.observation_manager = manager
        self.observation_space = manager.space
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.action_manager = SimpleNamespace(active_terms=["action"], action_term_dim=[1], total_action_dim=1)


def test_lerobot_builtin_camera_metadata_and_hwc_conversion(builtin_camera):
    from agxcave.agxrl.lerobot.dataset_utils import get_features_from_env, prepare_obs_for_lerobot

    env, _, _, term, expected_hwc = builtin_camera
    group = HistoryGroup(concatenate_terms=False, value=term)
    manager = ObservationManager({"images": group}, cast(ManagerBasedEnv, env))
    features = get_features_from_env(FeatureEnv(manager))
    image_feature = features["observation.images.value"]
    assert image_feature["dtype"] == "image"
    assert image_feature["shape"] == (expected_hwc.shape[2], *expected_hwc.shape[:2])
    converted = prepare_obs_for_lerobot(manager.observations, features)["value"]
    np.testing.assert_allclose(converted, expected_hwc)
    assert converted.flags.c_contiguous


@pytest.mark.parametrize("builtin_camera", ["depth"], indirect=True)
def test_lerobot_collection_rejects_normalized_depth_before_creating_dataset(builtin_camera, tmp_path):
    from agxcave.agxrl.lerobot.dataset_utils import create_or_open_dataset, get_features_from_env

    env, _, _, term, _ = builtin_camera
    term.params["max_depth"] = 8.0
    group = HistoryGroup(concatenate_terms=False, value=term)
    manager = ObservationManager({"images": group}, cast(ManagerBasedEnv, env))
    features = get_features_from_env(FeatureEnv(manager))
    output_root = tmp_path / "normalized_depth"

    with pytest.raises(ValueError, match=r"Remove 'max_depth'.*observation\.images\.value"):
        create_or_open_dataset(
            repo_id="agx/normalized_depth", fps=10, features=features, output_root=output_root, use_videos=False
        )
    assert not output_root.exists()


def test_lerobot_flat_history_features_match_values():
    from agxcave.agxrl.lerobot.dataset_utils import get_features_from_env, prepare_obs_for_lerobot

    manager, env = make_manager(num_steps=2)
    features = get_features_from_env(FeatureEnv(manager))
    env.value.fill_(3)
    converted = prepare_obs_for_lerobot(manager.compute(), features)
    assert features["observation.policy"]["shape"] == (4,)
    assert [converted[f"value_{i}"].item() for i in range(4)] == [1, 2, 3, 3]


@pytest.mark.parametrize("flatten,concatenate", [(False, True), (True, False)])
def test_lerobot_rejects_unsupported_history_layouts(flatten, concatenate):
    from agxcave.agxrl.lerobot.dataset_utils import get_features_from_env

    manager, _ = make_manager(flatten=flatten, concatenate=concatenate)
    with pytest.raises(NotImplementedError, match="flattened, concatenated"):
        get_features_from_env(FeatureEnv(manager))


def test_separate_collection_policy_uses_reset_sample_then_advances_once_per_action():
    from stable_baselines3.common.base_class import BaseAlgorithm
    from agxcave.agxrl.lerobot.policy_control_utils import _PolicyAction, _PolicyObsWrapper

    seen = []

    class Model:
        def predict(self, observations, *, deterministic):
            seen.append(observations.copy())
            return np.zeros(1, dtype=np.float32), None

    manager, env = make_manager(num_steps=2)
    action = _PolicyAction(cast(BaseAlgorithm, Model()), _PolicyObsWrapper(FeatureEnv(manager), manager), None, True)
    action.reset()
    env.value.fill_(3)
    action(None)
    np.testing.assert_array_equal(seen[-1], [1, 2, 1, 2])
    action(None)
    np.testing.assert_array_equal(seen[-1], [1, 2, 3, 3])
    env.value.fill_(7)
    action.reset()
    action(None)
    np.testing.assert_array_equal(seen[-1], [7, 7, 7, 7])


def test_native_environment_initializes_once_steps_and_resets_history():
    import agxcave.agxtasks  # noqa: F401
    from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

    samples = []

    def simulation_time(env):
        samples.append(env.sim.getTimeStamp())
        return torch.tensor([[samples[-1]]], dtype=torch.float32)

    cfg = parse_env_cfg("agxcave/Lift-Cube-Franka-v0", headless=True, render_interval=0)
    group = HistoryGroup()
    group.value.func = simulation_time
    cfg.observations = {"policy": group}
    cfg.sim.dt = 0.01
    cfg.decimation = 2
    env = ManagerBasedEnv(cfg)
    try:
        assert len(samples) == 1
        initial, _ = env.reset()
        assert len(samples) == 2
        initial_time = env.sim.getTimeStamp()
        torch.testing.assert_close(initial["policy"], torch.full((1, 3), initial_time))
        observation = cast(dict[str, torch.Tensor], initial)
        action_space = cast(gym.spaces.Box, env.action_space)
        for _ in range(4):
            observation = cast(dict[str, torch.Tensor], env.step(np.zeros(action_space.shape, dtype=np.float32))[0])
        assert len(samples) == 6
        expected = torch.tensor([[initial_time + i * env.step_dt for i in (2, 3, 4)]])
        torch.testing.assert_close(observation["policy"], expected)
        env.observation_manager.get_active_iterable_terms()
        cached = cast(dict[str, torch.Tensor], env.step(None)[0])
        assert len(samples) == 6
        torch.testing.assert_close(cached["policy"], expected)
        reset, _ = env.reset()
        assert len(samples) == 7
        torch.testing.assert_close(reset["policy"], torch.full((1, 3), env.sim.getTimeStamp()))
    finally:
        env.close()
