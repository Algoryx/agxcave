"""Remote chunk playback with simulation waits and isolated episode resets."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import numpy as np
from lerobot.inference import RemoteInferenceConfig
from lerobot.lerobot_types import RobotObservation
from lerobot.remote_inference import RemoteClient, RemoteInferenceEngine, ServerConfig

from .remote_contract import validate_environment_contract, validate_playback_contract

if TYPE_CHECKING:
    from .agxcave_robot import AgxCaveRobot

logger = logging.getLogger(__name__)


def prepare_remote_observation(observation: RobotObservation, features: dict) -> dict[str, np.ndarray]:
    """Group the robot's flat sensory values into the deployment's selected policy features."""
    result = {}
    for name, feature in features.items():
        if not name.startswith("observation."):
            continue
        if feature["dtype"] in {"image", "video"}:
            result[name] = np.asarray(observation[name])
        else:
            result[name] = np.asarray(
                [observation[f"{name}.{component}"] for component in feature["names"]],
                dtype=feature["dtype"],
            )
    return result


class AgxCaveRobotClient:
    """Own remote playback; only the calling thread accesses the simulation."""

    def __init__(
        self,
        config: RemoteInferenceConfig,
        robot: AgxCaveRobot,
        contract: ServerConfig,
        *,
        num_episodes: int = 10,
    ) -> None:
        if num_episodes <= 0:
            raise ValueError("num_episodes must be positive.")
        self.config = config
        self.robot = robot
        self.contract = contract
        self.num_episodes = num_episodes
        self.client: RemoteClient | None = None
        self.engine: RemoteInferenceEngine | None = None

    def start(self, task: str = "") -> None:
        validate_playback_contract(self.contract)
        self.robot.connect()
        validate_environment_contract(self.contract, self.robot.features, self.robot.control_dt)
        if self.contract.robot_type and self.contract.robot_type != self.robot.config.task:
            raise ValueError("Deployment robot_type must match the AGXCave task.")
        self.client = RemoteClient.connect(self.config)
        if len(task) > self.client.descriptor["limits"]["max_input_chars"]:
            raise ValueError("Task prompt exceeds the deployment's text limit.")
        action = self.contract.action_feature
        if action is None:
            raise ValueError("Deployment requires an action feature.")
        self.client.admit(
            features=tuple(self.contract.features),
            action_feature=action,
            semantics=self.config.semantics,
            action_interval=self.robot.control_dt,
            mode="chunk",
        )
        self.engine = RemoteInferenceEngine(self.client, self.config, task=task)
        self.engine.start()
        self.engine.resume()

    def _check_connection(self) -> None:
        if self.engine is None or self.client is None:
            raise RuntimeError("Remote playback has not started.")
        if self.engine.failed:
            raise RuntimeError(f"Remote playback failed: {self.engine.failure_traceback}")
        if not self.client.present:
            raise ConnectionError("Policy server disconnected; restart playback explicitly.")

    def _reset_for_next_episode(self) -> None:
        if self.engine is None:
            raise RuntimeError("Remote playback has not started.")
        # reset invalidates buffered/in-flight actions immediately. The worker gates
        # new requests and dispatch until the server acknowledges the full reset.
        self.engine.reset()
        self.robot.reset(seed=self.robot.config.seed + self.robot.episode_index)
        self.engine.resume()

    def control_loop(self) -> str:
        if self.engine is None:
            raise RuntimeError("Remote playback has not started.")
        next_action_at = time.monotonic()
        while True:
            if self.robot.viewer_has_closed():
                return "viewer_closed"
            self._check_connection()
            captured_at = time.monotonic()
            observation = prepare_remote_observation(self.robot.get_observation(), self.robot.features)
            self.engine.submit_observation(observation, captured_at)
            allowed = self.engine.dispatch_allowed()
            action = self.engine.get_action(None) if allowed and captured_at >= next_action_at else None
            if action is not None and self.engine.dispatch_allowed():
                array = action.detach().cpu().numpy().reshape(-1)
                if array.size != len(self.robot.action_names) or not np.isfinite(array).all():
                    raise ValueError("Deployment returned invalid action dimensions or non-finite values.")
                self.robot.send_action(dict(zip(self.robot.action_names, array, strict=True)))
                self.engine.record_dispatch()
                # Never catch up with a burst after an inference/simulation delay.
                next_action_at = max(captured_at + self.robot.control_dt, time.monotonic())
                if self.robot.last_terminated or self.robot.last_truncated:
                    logger.info("Completed AGXCave episode %d.", self.robot.episode_index)
                    if self.robot.episode_index >= self.num_episodes:
                        return "completed"
                    self._reset_for_next_episode()
            else:
                self.robot.hold()
                self.engine.acknowledge_hold()
                self._check_connection()
                self.robot.render_wait()
                time.sleep(min(0.005, max(0.001, next_action_at - time.monotonic())))

    def stop(self) -> None:
        try:
            if self.engine is not None:
                self.engine.stop()
            elif self.client is not None:
                self.client.close()
        finally:
            self.robot.disconnect()
