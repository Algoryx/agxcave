"""Exercise the LeRobot engine through AGX Cave playback and controlled remote peers."""

import logging
import time
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import gymnasium as gym
from lerobot.inference import RemoteInferenceConfig
from lerobot.remote_inference import RemoteInferenceEngine, RemoteClient

from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobot, AgxCaveRobotConfig
from agxcave.agxrl.lerobot.async_inference import AgxCaveRobotClient, prepare_remote_observation
from lerobot_remote_helpers import ControlledClient, SimulationRobot, contract


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.002)
    raise AssertionError("Condition did not become true")


def started_engine(client: AgxCaveRobotClient) -> RemoteInferenceEngine:
    engine = client.engine
    if engine is None:
        pytest.fail("Playback did not create an inference engine")
    return engine


def playback(monkeypatch, robot=None, **kwargs):
    peer = ControlledClient()
    monkeypatch.setattr(RemoteClient, "connect", lambda config: peer)
    config = RemoteInferenceConfig(deployment="test", semantics="task-v1", **kwargs)
    client = AgxCaveRobotClient(config, cast(AgxCaveRobot, robot or SimulationRobot()), contract(), num_episodes=2)
    return client, peer


def test_async_logs_use_isolated_directory_after_working_directory_changes(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    logger = logging.getLogger("lerobot.remote_inference.engine")
    logger.warning("isolated async log message")
    handlers = [
        handler for handler in logging.getLogger("lerobot").handlers if isinstance(handler, logging.FileHandler)
    ]
    assert len(handlers) == 1
    handler = handlers[0]
    handler.flush()
    path = Path(handler.baseFilename)
    assert path.is_absolute() and not path.is_relative_to(tmp_path)
    assert not (tmp_path / "logs").exists()
    assert "isolated async log message" in path.read_text()


def test_prepare_raw_observation_preserves_grouped_vector_features():
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["j0", "j1"]},
        "observation.environment_state": {"dtype": "float32", "shape": (2,), "names": ["object", "target"]},
        "action": {"dtype": "float32", "shape": (1,), "names": ["motor"]},
    }
    robot = AgxCaveRobot(AgxCaveRobotConfig(task="task", policy_features={}))
    robot.features = features
    robot.obs = {"state": torch.tensor([[1.0, 2.0]]), "environment_state": torch.tensor([[3.0, 4.0]])}
    robot._is_connected = True
    robot._env = Mock(spec=gym.Env)
    result = prepare_remote_observation(robot.get_observation(), robot.features)
    assert set(result) == {"observation.state", "observation.environment_state"}
    np.testing.assert_array_equal(result["observation.state"], [1.0, 2.0])
    np.testing.assert_array_equal(result["observation.environment_state"], [3.0, 4.0])


def test_async_client_discards_actions_from_previous_episode(monkeypatch):
    client, peer = playback(monkeypatch)
    peer.action_release.clear()
    try:
        client.start()
        engine = started_engine(client)
        engine.submit_observation(prepare_remote_observation(client.robot.get_observation(), client.robot.features))
        assert peer.action_started.wait(2)
        old_request = peer.requests[0]
        client._reset_for_next_episode()
        peer.action_release.set()
        wait_for(lambda: ("reset", 1) in peer.controls)
        # The old request completed, but it cannot populate the new generation.
        assert old_request.generation == 0
        assert engine.get_action(None) is None
        assert engine.runtime.queue.empty()
    finally:
        peer.action_release.set()
        client.stop()


def test_async_client_resets_environment_and_clears_queue_at_episode_boundary(monkeypatch):
    client, peer = playback(monkeypatch)
    try:
        client.start()
        client.control_loop()
        assert client.robot.episode_index == 2
        assert cast(SimulationRobot, client.robot).reset_seeds == [11]
        assert peer.controls == [("reset", 0), ("reset", 1)]
        assert cast(SimulationRobot, client.robot).actions[:2] == [(0, 1.0), (0, 1.0)]
        assert cast(SimulationRobot, client.robot).actions[2:] == [(1, 2.0), (1, 2.0)]
    finally:
        client.stop()
    assert peer.closed.wait(2)
    assert cast(SimulationRobot, client.robot).disconnected


def test_async_episode_tag_resets_server_policy_once_per_episode(monkeypatch):
    # Generation reset acknowledgment replaces the old observation episode tag.
    client, peer = playback(monkeypatch)
    try:
        client.start()
        peer.control_started.clear()
        peer.control_release.clear()
        client._reset_for_next_episode()
        assert peer.control_started.wait(2)
        started_engine(client).submit_observation(
            prepare_remote_observation(client.robot.get_observation(), client.robot.features)
        )
        assert not started_engine(client).dispatch_allowed()
        assert not peer.action_started.wait(0.02)
        peer.control_release.set()
        wait_for(lambda: not started_engine(client).runtime.held)
        started_engine(client).submit_observation(
            prepare_remote_observation(client.robot.get_observation(), client.robot.features)
        )
        assert peer.action_started.wait(2)
        assert peer.controls == [("reset", 0), ("reset", 1)]
    finally:
        peer.control_release.set()
        client.stop()


@pytest.mark.parametrize("failure", [ConnectionError("lost connection"), TimeoutError("action response deadline")])
def test_remote_failure_cleans_up_without_advancing_simulation(monkeypatch, failure):
    client, peer = playback(monkeypatch)
    peer.error = failure
    try:
        client.start()
        with pytest.raises(RuntimeError, match=str(failure)):
            client.control_loop()
        assert cast(SimulationRobot, client.robot).steps == 0
    finally:
        client.stop()
    assert peer.closed.wait(2) and cast(SimulationRobot, client.robot).disconnected


def test_simulation_wait_keeps_viewer_responsive_without_steps(monkeypatch):
    from agxcave.agxenvs.sim.simulation_context import ExitException

    robot = SimulationRobot(close_after_waits=5)
    client, peer = playback(monkeypatch, robot)
    peer.action_release.clear()
    try:
        client.start()
        with pytest.raises(ExitException, match="viewer session ended"):
            client.control_loop()
        assert robot.waits == 5 and robot.steps == 0
    finally:
        peer.action_release.set()
        client.stop()


def test_aligned_replacement_uses_unexecuted_suffix():
    peer = ControlledClient()
    config = RemoteInferenceConfig(deployment="test", semantics="task-v1", chunk_merge="aligned")
    engine = RemoteInferenceEngine(cast(RemoteClient, peer), config)
    # Drive observation capture and request timing from the same clock.
    now = 1.0
    engine.runtime.clock = lambda: now
    features = {"observation.state": np.zeros(2, dtype=np.float32)}
    engine.resume()
    engine.submit_observation(features, capture_time=now)
    observation = engine._observation
    assert observation is not None  # submit_observation must publish a snapshot.
    request = engine.runtime.begin(observation)
    assert request is not None  # The initial request must be eligible.
    assert engine.runtime.accept(request, peer.infer(request, cancelled=lambda: False), task_version=0)
    torch.testing.assert_close(engine.get_action(None), torch.tensor([1.0]))
    now += peer.capabilities.action_interval
    engine.submit_observation(features, capture_time=now)
    observation = engine._observation
    assert observation is not None  # The second capture must replace the first.
    request = engine.runtime.begin(observation)
    assert request is not None
    # An endpoint is committed while the next prediction is running.
    engine.get_action(None)
    result = peer.infer(request, cancelled=lambda: False)
    result.canonical_actions[:] = 7
    assert engine.runtime.accept(request, result, task_version=0)
    assert engine.runtime.last_accept["trimmed_actions"] == 1
    torch.testing.assert_close(engine.get_action(None), torch.tensor([7.0]))


def test_startup_timeout_ends_simulation_wait(monkeypatch):
    client, peer = playback(monkeypatch, startup_timeout_s=0.02, action_timeout_s=0.1)
    peer.action_release.clear()
    try:
        client.start()
        with pytest.raises(RuntimeError, match="Initial action deadline"):
            client.control_loop()
        assert cast(SimulationRobot, client.robot).steps == 0 and cast(SimulationRobot, client.robot).waits > 0
    finally:
        peer.action_release.set()
        client.stop()


def test_disconnection_requires_restart(monkeypatch):
    client, peer = playback(monkeypatch)
    try:
        client.start()
        peer.present = False
        with pytest.raises(ConnectionError, match="restart playback explicitly"):
            client.control_loop()
        assert cast(SimulationRobot, client.robot).steps == 0
    finally:
        client.stop()


def test_failed_reset_never_dispatches_next_episode(monkeypatch):
    client, peer = playback(monkeypatch)
    try:
        client.start()

        def failed_control(operation, generation, *, cancelled=None):
            raise TimeoutError("reset acknowledgement failed")

        peer.control = failed_control
        client._reset_for_next_episode()
        with pytest.raises(RuntimeError, match="reset acknowledgement failed"):
            client.control_loop()
        assert cast(SimulationRobot, client.robot).steps == 0 and cast(SimulationRobot, client.robot).actions == []
    finally:
        client.stop()


def test_active_buffer_starvation_pauses_physics_then_fails(monkeypatch):
    robot = SimulationRobot(steps_per_episode=100)
    client, peer = playback(monkeypatch, robot, action_timeout_s=1, action_starvation_grace_s=0.02)
    original_infer = peer.infer

    def delayed_refill(request, *, cancelled):
        if peer.requests:
            peer.action_release.clear()
        return original_infer(request, cancelled=cancelled)

    peer.infer = delayed_refill
    try:
        client.start()
        with pytest.raises(RuntimeError, match="starvation grace expired"):
            client.control_loop()
        assert robot.steps == 8 and robot.episode_index == 0
        assert robot.waits > 0
    finally:
        peer.action_release.set()
        client.stop()
