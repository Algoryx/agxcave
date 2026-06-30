# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com


"""Data collectors for different types of demonstration collection."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any, Callable, Dict, Literal

from dataclasses import dataclass, field
import gymnasium as gym
from lerobot.utils.feature_utils import build_dataset_frame
from lerobot.utils.constants import OBS_STR, ACTION

import agxcave.agxtasks  # noqa: F401 - register tasks
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxrl.lerobot.dataset_utils import prepare_obs_for_lerobot, prepare_act_for_lerobot


logger = logging.getLogger(__name__)
ControlMode = Literal["human", "random", "policy"]


@dataclass
class EpisodeBuffer:
    """Frames recorded for one episode before they are written to the dataset."""

    frames: list[dict[str, Any]] = field(default_factory=list)

    def add_frame(self, frame: dict[str, Any]) -> None:
        self.frames.append(frame)

    def __len__(self) -> int:
        return len(self.frames)


class LeRobotCollector:
    """
    Collects one episode at a time from an AGXCave environment.

    The collector only records frames into an EpisodeBuffer. Dataset writing is
    handled by the caller so single-process and multi-process collection use the
    same save path.
    """

    def __init__(
        self,
        env: gym.Env,
        features: Dict[str, Any],
        task_name: str,
        control: ControlMode = "human",
        policy: Callable[[Any], Any] | None = None,
    ) -> None:
        self.env = env
        self.features = features
        self.task_name = task_name
        self.control = control
        self.policy = policy

        self._man_env: ManagerBasedEnv = env.unwrapped  # type: ignore

        if self.control == "policy" and self.policy is None:
            raise ValueError("control='policy' requires a policy callable")

    def _sample_random_action(self):
        space = self.env.action_space
        if space is None:
            raise RuntimeError("No action space found to sample random actions.")
        return space.sample()

    def _propose_action(self, obs: Any, info: Dict[str, Any], step_idx: int):
        if self.control == "human":
            return None  # env pulls human input internally
        if self.control == "random":
            return self._sample_random_action()
        # control == "policy"
        assert self.policy is not None
        return self.policy(obs)

    def collect_episode(self) -> EpisodeBuffer:
        """
        Collect one episode and return its frames.
        """
        obs, info = self.env.reset()
        done = truncated = False
        steps = 0
        buffer = EpisodeBuffer()

        while not (done or truncated):
            action_cmd = self._propose_action(obs, info, steps)

            # Let env step and if the proposed action is None teleop is in control
            obs, reward, done, truncated, info = self.env.step(action_cmd)

            # Since no observations are being updated in ManagerBasedEnv when action is None, do it manually
            if action_cmd is None and info.get("teleop_override") == 0:
                obs = self._man_env.observation_manager.compute()

            action_exec = self._man_env.action_manager.action.numpy()

            # Build and add frame; timestamp is handled internally by LeRobot
            le_obs = prepare_obs_for_lerobot(obs, self.features)
            le_obs_frame = build_dataset_frame(self.features, le_obs, prefix=OBS_STR)
            le_act = prepare_act_for_lerobot(action_exec, self.features)
            le_act_frame = build_dataset_frame(self.features, le_act, prefix=ACTION)

            frame = {**le_obs_frame, **le_act_frame, "task": self.task_name}
            buffer.add_frame(frame)

            steps += 1

            if info.get("teleop_terminate_episode", False):
                logger.info("Episode terminated by teleoperation")
                break

        return buffer

    def collect_many(self, num_episodes: int) -> Iterator[EpisodeBuffer]:
        """
        Collect multiple episodes and yield non-empty episode buffers.
        """
        for ep in range(1, num_episodes + 1):
            logger.info("Collecting episode %d/%d", ep, num_episodes)
            if self.control == "human":
                logger.info("Operate robot. Keyboard 't' or joystick L2 ends episode. Ctrl+C to stop.")
            else:
                logger.info("Ctrl+C stops collection early.")

            try:
                buffer = self.collect_episode()
            except KeyboardInterrupt:
                logger.warning("Interrupted during episode; stopping collection.")
                break

            logger.info("Episode finished with %d frames", len(buffer))
            if len(buffer) > 0:
                yield buffer
            else:
                logger.warning("Episode %d had no frames; skipped.", ep)

    # Allows use with a "with" block and guarantees cleanup.
    def close(self) -> None:
        self.env.close()

    def __enter__(self) -> "LeRobotCollector":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()
