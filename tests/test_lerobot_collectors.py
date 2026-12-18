from typing import cast
from types import SimpleNamespace
from unittest.mock import Mock
import logging

import gymnasium as gym
import numpy as np
import pytest
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.feature_utils import dataset_to_policy_features

from agxcave.agxenvs.managers.action_manager import ActionAcceptance
from agxcave.agxrl.lerobot.collectors import LeRobotCollector
from agxcave.agxrl.lerobot.dataset_utils import ACTION_ACCEPTANCE_ANNOTATION, get_features_from_env

FEATURES = {
    "observation.state": {
        "dtype": "float32",
        "shape": (2,),
        "names": ["position", "last_action"],
    },
    "action": {
        "dtype": "float32",
        "shape": (1,),
        "names": ["target_action"],
    },
}
ANNOTATED_FEATURES = {
    **FEATURES,
    ACTION_ACCEPTANCE_ANNOTATION: {
        "dtype": "int64",
        "shape": (1,),
        "names": None,
    },
}


class FakeDataset:
    def __init__(self):
        self.frames = []

    def add_frame(self, frame):
        self.frames.append(frame)

    def save_episode(self):
        return None

    def finalize(self):
        return None


class FakeActionManager:
    def __init__(self, acceptance=None):
        self.action = torch.zeros(1)
        self.action_was_accepted = acceptance


class FakeEnv:
    def __init__(self, acceptance=None):
        self.unwrapped = self
        self.action_manager = FakeActionManager(acceptance)
        self.teleoperation_manager = None
        self.observation_manager: SimpleNamespace | None = None
        self._obs = {"state": torch.tensor([[10.0, 0.0]])}
        self._steps = 0

    def reset(self):
        return self._obs, {}

    def step(self, action) -> tuple[dict[str, torch.Tensor], float, bool, bool, dict[str, object]]:
        self._steps += 1
        action_value = float(np.asarray(action).reshape(-1)[0])
        self.action_manager.action = torch.tensor([action_value])
        self._obs = {"state": torch.tensor([[20.0, action_value]])}
        return self._obs, 0.0, True, False, {}

    @property
    def action_space(self):
        raise AssertionError("policy-controlled test should not sample random actions")


class FakeObservationManager:
    def __init__(self):
        self.active_terms = {"state": ["position"]}
        self.group_obs_term_dim: dict[str, list[tuple[int, ...]]] = {"state": [(1,)]}
        self.group_obs_concatenate = {"state": True}
        self.group_obs_dim = {"state": (1,)}
        self.group_obs_history_length = {"state": {"position": 1}}


class FakeFeatureActionManager:
    def __init__(self, acceptance):
        self.active_terms = ["arm"]
        self.action_term_dim = [3]
        self.total_action_dim = 3
        self.action_was_accepted = acceptance


class FakeFeatureEnv:
    def __init__(self, acceptance):
        self.unwrapped = self
        self.observation_manager = FakeObservationManager()
        self.action_manager = FakeFeatureActionManager(acceptance)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)


@pytest.mark.parametrize(
    "group, shapes, error",
    [
        ("policy", {"state": (1, 2), "camera": (1, 3, 64, 64)}, "policy.*state"),
        ("images", {"front": (1, 4, 64, 64)}, r"images\.front.*4 channels"),
    ],
    ids=["mixed-nonconcatenated-group", "unsupported-image-channels"],
)
def test_collection_rejects_invalid_image_groups(group, shapes, error):
    env = FakeFeatureEnv(None)
    manager = env.observation_manager
    manager.active_terms = {group: list(shapes)}
    manager.group_obs_term_dim = {group: list(shapes.values())}
    manager.group_obs_concatenate = {group: False}
    manager.group_obs_history_length = {group: dict.fromkeys(shapes, 1)}
    with pytest.raises(ValueError, match=error):
        get_features_from_env(env)


def test_collect_episode_preserves_nonfinite_depth_and_warns_once_per_feature(caplog):
    pixels = [1.0, np.nan, np.inf, -np.inf]
    depth = torch.tensor(pixels).reshape(1, 1, 1, 4)
    valid = torch.ones_like(depth)
    observations = {"images": {"front": depth, "rear": depth}}
    env = Mock(spec=gym.Env)
    env.unwrapped.action_manager = FakeActionManager()
    env.reset.return_value = ({"images": {"front": valid, "rear": valid}}, {})
    env.step.side_effect = [(observations, 0.0, done, False, {}) for done in (False, False, True)]

    keys = ["observation.images.front", "observation.images.rear"]
    depth_feature = {
        "dtype": "image",
        "shape": (1, 1, 4),
        "names": ["channel", "height", "width"],
        "info": {"is_depth_map": True, "depth_unit": "mm"},
    }
    dataset = FakeDataset()
    collector = LeRobotCollector(
        env,
        cast(LeRobotDataset, dataset),
        {"action": FEATURES["action"], **dict.fromkeys(keys, depth_feature)},
        task_name="lift cube",
        control="policy",
        policy=lambda obs: np.array([3.0], dtype=np.float32),
    )

    logger = "agxcave.agxrl.lerobot.collectors"
    with caplog.at_level(logging.WARNING, logger=logger):
        assert collector.collect_episode() == 3

    records = [record for record in caplog.records if record.name == logger]
    assert len(records) == len(keys)
    assert all(record.levelno == logging.WARNING and "statistics" in record.getMessage() for record in records)
    assert len(dataset.frames) == 3
    for key in keys:
        assert sum(key in record.getMessage() for record in records) == 1
        np.testing.assert_array_equal(dataset.frames[0][key], np.full((1, 4, 1), 1000.0))
        for frame in dataset.frames[1:]:
            np.testing.assert_array_equal(frame[key], np.array(pixels).reshape(1, 4, 1) * 1000)
    np.testing.assert_array_equal(depth.numpy().reshape(-1), pixels)


def test_collect_episode_records_observation_before_action_step():
    env = FakeEnv()
    dataset = FakeDataset()
    collector = LeRobotCollector(
        cast(gym.Env, env),
        cast(LeRobotDataset, dataset),
        FEATURES,
        task_name="lift cube",
        control="policy",
        policy=lambda obs: np.array([3.0], dtype=np.float32),
    )

    steps = collector.collect_episode()

    assert steps == 1
    assert len(dataset.frames) == 1
    frame = dataset.frames[0]
    np.testing.assert_array_equal(frame["observation.state"], np.array([10.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(frame["action"], np.array([3.0], dtype=np.float32))


@pytest.mark.parametrize("terminate_while_paused", [False, True])
def test_collect_episode_skips_paused_frames_and_preserves_policy_state(terminate_while_paused):
    class PausedEnv(FakeEnv):
        def step(self, action):
            self._steps += 1
            if self._steps <= 3:
                # A real paused environment never computes a fresh observation.
                return (
                    self._obs,
                    0.0,
                    terminate_while_paused,
                    False,
                    {
                        "teleop_paused": True,
                        "action_source": "none",
                    },
                )
            return super().step(action)

    env = PausedEnv(ActionAcceptance.ACCEPTED)
    dataset = FakeDataset()
    policy_calls = []

    def policy(obs):
        policy_calls.append(obs)
        return np.array([3.0], dtype=np.float32)

    collector = LeRobotCollector(
        cast(gym.Env, env),
        cast(LeRobotDataset, dataset),
        FEATURES,
        task_name="lift cube",
        control="policy",
        policy=policy,
    )
    frames = collector.collect_episode()
    assert len(policy_calls) == 1
    assert frames == (0 if terminate_while_paused else 1)
    assert len(dataset.frames) == frames
    if not terminate_while_paused:
        np.testing.assert_array_equal(dataset.frames[0]["observation.state"], [10.0, 0.0])
        np.testing.assert_array_equal(dataset.frames[0]["action"], [3.0])
        assert collector._evaluated_task_space_actions == 1


def test_collect_episode_filters_rejected_task_space_action_by_default():
    env = FakeEnv(ActionAcceptance.REJECTED)
    dataset = FakeDataset()
    collector = LeRobotCollector(
        cast(gym.Env, env),
        cast(LeRobotDataset, dataset),
        ANNOTATED_FEATURES,
        task_name="lift cube",
        control="policy",
        policy=lambda obs: np.array([3.0], dtype=np.float32),
    )

    frames = collector.collect_episode()

    assert frames == 0
    assert dataset.frames == []


def test_collect_episode_can_keep_rejected_task_space_action_with_annotation():
    env = FakeEnv(ActionAcceptance.REJECTED)
    dataset = FakeDataset()
    collector = LeRobotCollector(
        cast(gym.Env, env),
        cast(LeRobotDataset, dataset),
        ANNOTATED_FEATURES,
        task_name="lift cube",
        control="policy",
        policy=lambda obs: np.array([3.0], dtype=np.float32),
        keep_infeasible_actions=True,
    )

    frames = collector.collect_episode()

    assert frames == 1
    frame = dataset.frames[0]
    np.testing.assert_array_equal(frame["action"], np.array([3.0], dtype=np.float32))
    np.testing.assert_array_equal(frame[ACTION_ACCEPTANCE_ANNOTATION], np.array([0], dtype=np.int64))


def test_collect_episode_records_unknown_task_space_acceptance_as_minus_one():
    env = FakeEnv(ActionAcceptance.NOT_EVALUATED)
    dataset = FakeDataset()
    collector = LeRobotCollector(
        cast(gym.Env, env),
        cast(LeRobotDataset, dataset),
        ANNOTATED_FEATURES,
        task_name="lift cube",
        control="policy",
        policy=lambda obs: np.array([3.0], dtype=np.float32),
    )

    frames = collector.collect_episode()

    assert frames == 1
    np.testing.assert_array_equal(dataset.frames[0][ACTION_ACCEPTANCE_ANNOTATION], np.array([-1], dtype=np.int64))


def test_collect_episode_records_joint_space_acceptance_as_minus_one():
    env = FakeEnv()
    dataset = FakeDataset()
    collector = LeRobotCollector(
        cast(gym.Env, env),
        cast(LeRobotDataset, dataset),
        ANNOTATED_FEATURES,
        task_name="lift cube",
        control="policy",
        policy=lambda obs: np.array([3.0], dtype=np.float32),
    )

    frames = collector.collect_episode()

    assert frames == 1
    np.testing.assert_array_equal(dataset.frames[0][ACTION_ACCEPTANCE_ANNOTATION], np.array([-1], dtype=np.int64))


def test_opt_in_acceptance_annotation_is_not_a_policy_feature():
    features = get_features_from_env(
        FakeFeatureEnv(ActionAcceptance.NOT_EVALUATED),
        include_action_acceptance_annotation=True,
    )

    assert features[ACTION_ACCEPTANCE_ANNOTATION] == {
        "dtype": "int64",
        "shape": (1,),
        "names": None,
    }
    assert ACTION_ACCEPTANCE_ANNOTATION not in dataset_to_policy_features(features)


def test_standard_collection_features_omit_acceptance_annotation():
    features = get_features_from_env(FakeFeatureEnv(None))

    assert ACTION_ACCEPTANCE_ANNOTATION not in features


def test_policy_reset_callback_runs_before_first_action_of_each_episode():
    events: list[str] = []

    def reset_policy() -> None:
        events.append("reset")

    def policy(obs: object) -> np.ndarray:
        events.append("action")
        return np.array([3.0], dtype=np.float32)

    collector = LeRobotCollector(
        cast(gym.Env, FakeEnv()),
        cast(LeRobotDataset, FakeDataset()),
        FEATURES,
        task_name="lift cube",
        control="policy",
        policy=policy,
        policy_reset=reset_policy,
    )
    collector.collect_episode()
    collector.collect_episode()
    assert events == ["reset", "action", "reset", "action"]


@pytest.mark.parametrize("action_source", ["none", "teleop"])
def test_human_collection_computes_only_when_environment_skips_observations(action_source):
    calls = []

    class HumanEnv(FakeEnv):
        def step(self, action):
            assert action is None
            return self._obs, 0.0, True, False, {"action_source": action_source}

    env = HumanEnv()
    env.observation_manager = SimpleNamespace(compute=lambda: calls.append("compute") or env._obs)
    collector = LeRobotCollector(
        cast(gym.Env, env), cast(LeRobotDataset, FakeDataset()), FEATURES, task_name="lift cube", control="human"
    )
    assert collector.collect_episode() == 1
    assert calls == (["compute"] if action_source == "none" else [])


@pytest.mark.parametrize("ending", ["teleop", "task", "timeout", "task_and_teleop"])
@pytest.mark.parametrize("action_source", ["none", "teleop"])
@pytest.mark.parametrize(
    ("acceptance", "keep_infeasible_actions"),
    [
        (None, False),
        (ActionAcceptance.ACCEPTED, False),
        (ActionAcceptance.REJECTED, False),
        (ActionAcceptance.REJECTED, True),
    ],
)
def test_human_collection_processes_final_step_before_exit(
    caplog, ending, action_source, acceptance, keep_infeasible_actions
):
    refresh_steps = []

    class HumanEnv(FakeEnv):
        def step(self, action):
            assert action is None
            assert self._steps < 2, "collector must stop after the terminal step"
            self._steps += 1
            self.action_manager.action = torch.tensor([float(self._steps)])
            self.action_manager.action_was_accepted = acceptance if self._steps == 2 else ActionAcceptance.ACCEPTED
            if action_source == "teleop":
                self._obs = self.current_observation()
            terminal = self._steps == 2
            return (
                self._obs,
                0.0,
                terminal and ending != "timeout",
                terminal and ending == "timeout",
                {
                    "action_source": action_source,
                    "teleop_terminate_episode": terminal and ending in ("teleop", "task_and_teleop"),
                },
            )

        def current_observation(self):
            return {"state": torch.tensor([[10.0 * (self._steps + 1), float(self._steps)]])}

        def refresh_observation(self):
            refresh_steps.append(self._steps)
            return self.current_observation()

    env = HumanEnv()
    env.observation_manager = SimpleNamespace(compute=env.refresh_observation)
    dataset = FakeDataset()
    collector = LeRobotCollector(
        cast(gym.Env, env),
        cast(LeRobotDataset, dataset),
        ANNOTATED_FEATURES,
        task_name="lift cube",
        control="human",
        keep_infeasible_actions=keep_infeasible_actions,
    )

    with caplog.at_level(logging.INFO, logger="agxcave.agxrl.lerobot.collectors"):
        frames = collector.collect_episode()

    filtered = action_source == "teleop" and acceptance == ActionAcceptance.REJECTED and not keep_infeasible_actions
    assert frames == len(dataset.frames) == (1 if filtered else 2)
    assert env._steps == 2
    assert refresh_steps == ([1, 2] if action_source == "none" else [])
    np.testing.assert_array_equal(dataset.frames[0]["observation.state"], [10.0, 0.0])
    np.testing.assert_array_equal(dataset.frames[0]["action"], [1.0])
    if not filtered:
        final_frame = dataset.frames[-1]
        np.testing.assert_array_equal(final_frame["observation.state"], [20.0, 1.0])
        np.testing.assert_array_equal(final_frame["action"], [2.0])
        expected_acceptance = (
            ActionAcceptance.NOT_EVALUATED if action_source == "none" or acceptance is None else acceptance
        )
        np.testing.assert_array_equal(final_frame[ACTION_ACCEPTANCE_ANNOTATION], [expected_acceptance])
    assert caplog.messages == (
        ["Episode terminated by teleoperation"] if ending in ("teleop", "task_and_teleop") else []
    )
