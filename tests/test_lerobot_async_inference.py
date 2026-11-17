import logging
import threading
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from typing import cast

import torch
from lerobot.async_inference.helpers import TimedAction, TimedObservation

from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobot
from agxcave.agxrl.lerobot.async_inference import (
    AgxCaveRobotClient,
    _episode_index,
    _mark_episode,
    _reset_server_policy_for_episode,
    prepare_raw_observation,
)


def test_async_logs_use_isolated_directory_after_working_directory_changes(monkeypatch, tmp_path):
    from lerobot.async_inference.helpers import get_logger

    root_logger = logging.getLogger()
    original_handlers = root_logger.handlers[:]
    original_level = root_logger.level
    monkeypatch.chdir(tmp_path)
    try:
        logger = get_logger("test_async_isolation")
        logger.warning("isolated async log message")
        file_handlers = [handler for handler in root_logger.handlers if isinstance(handler, logging.FileHandler)]
        assert len(file_handlers) == 1
        handler = file_handlers[0]
        handler.flush()
        log_path = Path(handler.baseFilename)
        assert log_path.is_absolute()
        assert not log_path.is_relative_to(tmp_path)
        assert not (tmp_path / "logs").exists()
        assert "isolated async log message" in log_path.read_text(encoding="utf-8")
    finally:
        root_logger.handlers[:] = original_handlers
        root_logger.setLevel(original_level)


def test_prepare_raw_observation_preserves_grouped_vector_features():
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (2,),
            "names": ["joint_0", "joint_1"],
        },
        "observation.environment_state": {
            "dtype": "float32",
            "shape": (3,),
            "names": ["object_0", "object_1", "target_0"],
        },
        "action": {
            "dtype": "float32",
            "shape": (1,),
            "names": ["action_0"],
        },
    }
    robot_obs = {
        "joint_0": 1.0,
        "joint_1": 2.0,
        "object_0": 3.0,
        "object_1": 4.0,
        "target_0": 5.0,
        "action_0": 99.0,
        "task": "lift cube",
    }

    observation = prepare_raw_observation(robot_obs, features, policy_image_features={})

    assert set(observation) == {"observation.state", "observation.environment_state", "task"}
    torch.testing.assert_close(observation["observation.state"], torch.tensor([[1.0, 2.0]]))
    torch.testing.assert_close(
        observation["observation.environment_state"],
        torch.tensor([[3.0, 4.0, 5.0]]),
    )
    assert observation["task"] == "lift cube"


def test_async_client_discards_actions_from_previous_episode():
    client = object.__new__(AgxCaveRobotClient)
    client.robot = cast(AgxCaveRobot, SimpleNamespace(episode_index=1))
    client.action_queue = Queue()
    client.action_queue_lock = threading.Lock()
    client.latest_action = -1
    client.latest_action_lock = threading.Lock()
    client.logger = logging.getLogger("test_async_client_discards_actions")

    stale_action = _mark_episode(TimedAction(timestamp=0.0, timestep=0, action=torch.tensor([1.0])), 0)
    current_action = _mark_episode(TimedAction(timestamp=0.0, timestep=1, action=torch.tensor([2.0])), 1)

    client._aggregate_action_queues([stale_action, current_action])

    assert client.action_queue.qsize() == 1
    queued_action = client.action_queue.get_nowait()
    assert _episode_index(queued_action) == 1
    torch.testing.assert_close(queued_action.get_action(), torch.tensor([2.0]))


def test_async_client_resets_environment_and_clears_queue_at_episode_boundary():
    reset_seeds = []
    robot = SimpleNamespace(
        episode_index=2,
        config=SimpleNamespace(seed=10),
        reset=lambda seed: reset_seeds.append(seed),
    )
    client = object.__new__(AgxCaveRobotClient)
    client.robot = cast(AgxCaveRobot, robot)
    client.action_queue = Queue()
    client.action_queue.put(object())
    client.action_queue_lock = threading.Lock()
    client.latest_action = 20
    client.latest_action_lock = threading.Lock()
    client.must_go = threading.Event()
    client.logger = logging.getLogger("test_async_client_resets_environment")

    client._reset_for_next_episode()

    assert reset_seeds == [12]
    assert client.action_queue.empty()
    assert client.latest_action == -1
    assert client.must_go.is_set()


def test_async_episode_tag_resets_server_policy_once_per_episode():
    reset_calls = []
    server = SimpleNamespace(
        policy=SimpleNamespace(reset=lambda: reset_calls.append(True)),
        logger=logging.getLogger("test_async_episode_tag"),
        _predicted_timesteps={0, 1, 2},
        _predicted_timesteps_lock=threading.Lock(),
        last_processed_obs=object(),
        fps_tracker=SimpleNamespace(reset=lambda: None),
    )
    first_observation = _mark_episode(
        TimedObservation(timestamp=0.0, timestep=0, observation={}),
        0,
    )
    second_observation = _mark_episode(
        TimedObservation(timestamp=1.0, timestep=1, observation={}),
        1,
    )

    _reset_server_policy_for_episode(server, first_observation)
    _reset_server_policy_for_episode(server, first_observation)
    _reset_server_policy_for_episode(server, second_observation)

    assert reset_calls == [True, True]
    assert server._predicted_timesteps == {1}
    assert server.last_processed_obs is None
