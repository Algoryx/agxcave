# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com


"""Data collectors for different types of demonstration collection."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import gymnasium as gym
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame
from typing_extensions import Self

from agxcave.agxrl.lerobot.dataset_utils import prepare_act_for_lerobot, prepare_obs_for_lerobot

if TYPE_CHECKING:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv

logger = logging.getLogger(__name__)
ControlMode = Literal["human", "random", "policy"]


class LeRobotCollector:
    """
    Minimal collector that:
      - reads teleop actions from ManagerBasedEnv.action_manager
      - builds frames from features
      - appends to a LeRobotDataset
    LeRobotDataset.add_frame() auto-adds frame_index/timestamp and pops "task".
    """

    def __init__(
        self,
        env: gym.Env,
        dataset: LeRobotDataset,
        features: dict[str, Any],
        task_name: str,
        control: ControlMode = "human",
        policy: Callable[[Any], Any] | None = None,
    ) -> None:
        self.env = env
        self.dataset = dataset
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

    def _propose_action(self, obs: Any, info: dict[str, Any], step_idx: int):
        if self.control == "human":
            return None  # env pulls human input internally
        if self.control == "random":
            return self._sample_random_action()
        # control == "policy"
        assert self.policy is not None
        return self.policy(obs)

    def collect_episode(self) -> int:
        """
        Collect a single teleoperated episode.
        Returns the number of frames recorded.
        """
        obs, info = self.env.reset()
        done = truncated = False
        steps = 0

        while not (done or truncated):
            action_cmd = self._propose_action(obs, info, steps)

            # Let env step and if the proposed action is None teleop is in control
            obs_new, _, done, truncated, info = self.env.step(action_cmd)

            # Since no observations are being updated in ManagerBasedEnv when action is None, do it manually
            if action_cmd is None and info.get("teleop_override") == 0:
                obs_new = self._man_env.observation_manager.compute()

            # Get the action that was actually carried out
            action_exec = self._man_env.action_manager.action.numpy()

            # Build and add frame; timestamp is handled internally by LeRobot
            # LeRobot rows are aligned as observation_t -> action_t.
            le_obs = prepare_obs_for_lerobot(obs, self.features)
            le_obs_frame = build_dataset_frame(self.features, le_obs, prefix=OBS_STR)
            le_act = prepare_act_for_lerobot(action_exec, self.features)
            le_act_frame = build_dataset_frame(self.features, le_act, prefix=ACTION)

            frame = {**le_obs_frame, **le_act_frame, "task": self.task_name}
            self.dataset.add_frame(frame)

            steps += 1
            obs = obs_new

            if info.get("teleop_terminate_episode", False):
                logger.info("Episode terminated by teleoperation")
                break

        return steps

    def collect_many(self, num_episodes: int) -> int:
        """
        Collect multiple episodes, saving each episode after recording.
        Returns the number of successfully saved episodes.
        """
        saved = 0
        for ep in range(1, num_episodes + 1):
            logger.info("Collecting episode %d/%d", ep, num_episodes)
            if self.control == "human":
                logger.info("Operate robot. Keyboard 't' or joystick Y/Square ends episode. Ctrl+C to stop.")
            else:
                logger.info("Press Ctrl+C once to stop recording early and finalize the dataset.")
            try:
                n = self.collect_episode()
            except KeyboardInterrupt:
                logger.warning("Interrupted during episode; stopping collection.")
                return saved

            logger.info("Episode finished with %d frames", n)
            if n > 0:
                self.dataset.save_episode()
                saved += 1
                logger.info("Episode %d saved.", ep)
            else:
                logger.warning("Episode %d had no frames; skipped.", ep)
        return saved

    # Allows to work with a "with" block and guaranteees cleanup and finalize
    def close(self) -> None:
        try:
            self.env.close()
        finally:
            self.dataset.finalize()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()
