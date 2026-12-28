"""Data collectors for different types of demonstration collection."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Literal, Self, cast

import gymnasium as gym
import numpy as np
from lerobot.configs import is_depth_map
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame

from agxcave.agxenvs.managers.action_manager import ActionAcceptance
from agxcave.agxrl.lerobot.dataset_utils import (
    ACTION_ACCEPTANCE_ANNOTATION,
    prepare_act_for_lerobot,
    prepare_obs_for_lerobot,
)

if TYPE_CHECKING:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv

logger = logging.getLogger(__name__)
ControlMode = Literal["human", "random", "policy"]


class LeRobotCollector:
    """Collect demonstrations from an AGX Cave environment into a LeRobot dataset.

    Concatenated observation groups are recorded as float32 vectors.
    Non-concatenated image observations are interpreted by channel count:
        - Three channels: RGB images.
        - One channel: Depth in meters, recorded in millimeters.

    The collector assumes depth observations are in meters without checking
    the camera's configured output unit.
    """

    def __init__(
        self,
        env: gym.Env,
        dataset: LeRobotDataset,
        features: dict[str, Any],
        task_name: str,
        control: ControlMode = "human",
        policy: Callable[[Any], Any] | None = None,
        keep_infeasible_actions: bool = False,
        policy_reset: Callable[[], None] | None = None,
    ) -> None:
        self.env = env
        self.dataset = dataset
        self.features = features
        self.task_name = task_name
        self.control = control
        self.policy = policy
        self.keep_infeasible_actions = keep_infeasible_actions
        self.policy_reset = policy_reset
        self._depth_keys_to_check = [key for key, feature in features.items() if is_depth_map(feature)]
        self._acceptance_annotation_enabled = ACTION_ACCEPTANCE_ANNOTATION in features
        self._evaluated_task_space_actions = 0
        self._rejected_task_space_actions = 0
        self._filtered_task_space_actions = 0

        self._man_env = cast("ManagerBasedEnv", env.unwrapped)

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

    def _warn_on_nonfinite_depth(self, frame: dict[str, np.ndarray]) -> None:
        for key in self._depth_keys_to_check.copy():
            if not np.isfinite(frame[key]).all():
                logger.warning(
                    "Depth observation %r contains NaN or infinity. Recording continues with the original values. "
                    "Dataset statistics may be nonfinite. Recompute them after cleaning the depth data.",
                    key,
                )
                self._depth_keys_to_check.remove(key)

    def collect_episode(self) -> int:
        """
        Collect a single episode.
        Returns the number of frames recorded.
        """
        obs, info = self.env.reset()
        if self.policy_reset is not None:
            self.policy_reset()
        done = truncated = False
        env_steps = 0
        recorded_frames = 0
        action_cmd = None

        while not (done or truncated):
            if not info.get("teleop_paused", False):
                action_cmd = self._propose_action(obs, info, env_steps)

            # Let env step and if the proposed action is None teleop is in control
            obs_new, _, done, truncated, info = self.env.step(action_cmd)

            if info.get("teleop_paused", False):
                # No transition occurred: preserve observation/action alignment and policy state.
                continue

            # Since no observations are being updated in ManagerBasedEnv when action is None, do it manually
            if info.get("action_source") == "none":
                obs_new = self._man_env.observation_manager.compute()

            # The manager retains the requested policy-space action even if a controller rejects it.
            action_requested = self._man_env.action_manager.action.numpy()
            acceptance = self._man_env.action_manager.action_was_accepted
            if info.get("action_source") == "none":
                acceptance = ActionAcceptance.NOT_EVALUATED
            rejected = acceptance == ActionAcceptance.REJECTED
            if acceptance in (ActionAcceptance.REJECTED, ActionAcceptance.ACCEPTED):
                self._evaluated_task_space_actions += 1
            if rejected:
                self._rejected_task_space_actions += 1

            if rejected and not self.keep_infeasible_actions:
                self._filtered_task_space_actions += 1
            else:
                # Build and add frame; timestamp is handled internally by LeRobot.
                # LeRobot rows are aligned as observation_t -> action_t.
                le_obs = prepare_obs_for_lerobot(obs, self.features)
                le_obs_frame = build_dataset_frame(self.features, le_obs, prefix=OBS_STR)
                self._warn_on_nonfinite_depth(le_obs_frame)
                le_act = prepare_act_for_lerobot(action_requested, self.features)
                le_act_frame = build_dataset_frame(self.features, le_act, prefix=ACTION)

                frame = {**le_obs_frame, **le_act_frame, "task": self.task_name}
                if self._acceptance_annotation_enabled:
                    status = ActionAcceptance.NOT_EVALUATED if acceptance is None else acceptance
                    frame[ACTION_ACCEPTANCE_ANNOTATION] = np.asarray([status], dtype=np.int64)
                self.dataset.add_frame(frame)
                recorded_frames += 1

            env_steps += 1
            obs = obs_new

            if info.get("teleop_terminate_episode", False):
                logger.info("Episode terminated by teleoperation")

        return recorded_frames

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

    def close(self) -> None:
        if self._evaluated_task_space_actions:
            rejected_fraction = (
                self._rejected_task_space_actions / self._evaluated_task_space_actions
                if self._evaluated_task_space_actions
                else 0.0
            )
            logger.info(
                "Task-space action acceptance: %d rejected out of %d evaluated (%.2f%%); %d filtered.",
                self._rejected_task_space_actions,
                self._evaluated_task_space_actions,
                100.0 * rejected_fraction,
                self._filtered_task_space_actions,
            )
        try:
            self.env.close()
        finally:
            self.dataset.finalize()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()
