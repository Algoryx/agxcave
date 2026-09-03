"""Utilities for loading SB3 policies and building LeRobot action callbacks."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, Callable, cast

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from agxcave.agxenvs.managers.action_manager import ActionManager
from agxcave.agxenvs.managers.observation_manager import ObservationManager
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv

logger = logging.getLogger(__name__)


class _PolicyEnv(gym.Env):
    """Minimal Gym env used to load policy stats without running simulation."""

    def __init__(self, observation_space: gym.Space, action_space: gym.Space) -> None:
        super().__init__()
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        super().reset(seed=seed)
        return _dummy_observation(self.observation_space), {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        return _dummy_observation(self.observation_space), 0.0, False, False, {}


class _PolicyObsWrapper(EpisodeStatsWrapper):
    """Computes policy observations and applies the SB3 observation wrapper."""

    def __init__(self, env: gym.Env, observation_manager: ObservationManager) -> None:
        self.observation_manager = observation_manager
        super().__init__(_PolicyEnv(observation_manager.space, env.action_space))

    def compute_policy_obs(self) -> Any:
        return self.observation(self.observation_manager.compute())


def _dummy_observation(space: gym.Space) -> Any:
    if isinstance(space, gym.spaces.Box):
        return np.zeros(space.shape, dtype=space.dtype)
    if isinstance(space, gym.spaces.Dict):
        return {key: _dummy_observation(subspace) for key, subspace in space.spaces.items()}
    raise TypeError(f"Unsupported policy observation space: {type(space).__name__}")


def _batch_observation(obs: Any, space: gym.Space) -> Any:
    if isinstance(space, gym.spaces.Box):
        return np.asarray(obs)[np.newaxis, ...]
    if isinstance(space, gym.spaces.Dict):
        if not isinstance(obs, dict):
            raise TypeError("Expected a dict observation for Dict observation space.")
        return {key: _batch_observation(obs[key], subspace) for key, subspace in space.spaces.items()}
    raise TypeError(f"Unsupported policy observation space: {type(space).__name__}")


def _unbatch_observation(obs: Any, space: gym.Space) -> Any:
    if isinstance(space, gym.spaces.Box):
        return np.asarray(obs)[0]
    if isinstance(space, gym.spaces.Dict):
        if not isinstance(obs, dict):
            raise TypeError("Expected a dict observation for Dict observation space.")
        return {key: _unbatch_observation(obs[key], subspace) for key, subspace in space.spaces.items()}
    raise TypeError(f"Unsupported policy observation space: {type(space).__name__}")


def task_name_to_folder(task_name):
    if "Play" in task_name:  # remove play from task name if it exists
        task_name = task_name.replace("-Play", "")
    name = task_name.rsplit("/", 1)[-1].rsplit("-v", 1)[0]
    name = name.lower().replace("-", "_")
    return f"{name}_sb3"  # Add sb3 suffix


def load_sb3_policy_model(
    task_name: str, load_run: str, checkpoint: str | None, device: str, policy_obs_wrapepr: _PolicyObsWrapper
) -> tuple[BaseAlgorithm, VecNormalize | None]:
    """Load a saved SB3 policy and its optional VecNormalize statistics."""
    # Construct paths from simplified arguments
    folder_name = task_name_to_folder(task_name)
    run_dir = os.path.join("logs/sb3", folder_name, load_run)

    # Determine if using final model or checkpoint
    if checkpoint is None or checkpoint == "final":
        # Use final model files
        checkpoint_path = os.path.join(run_dir, "final_model.zip")
        vec_normalize_path = os.path.join(run_dir, "vec_normalize.pkl")
        model_type = "final model"
    else:
        # Use checkpoint files
        checkpoint_path = os.path.join(run_dir, f"model_checkpoint_{checkpoint}_steps.zip")
        vec_normalize_path = os.path.join(run_dir, f"vec_normalize_{checkpoint}_steps.pkl")
        model_type = f"checkpoint {checkpoint} steps"
    logger.info(f"Loading policy from directory: {run_dir}")
    logger.info(f"Loading {model_type}")

    # Auto-detect if normalization was used during training
    use_normalize = os.path.exists(vec_normalize_path)
    if use_normalize:
        logger.info(f"Found VecNormalize file: {vec_normalize_path}")
        logger.info("Using normalized observation for policy.")
    else:
        logger.info(f"No VecNormalize file found for {model_type}. Evaluation will not be normalized.")

    vec_normalize = None
    if use_normalize:
        vec_env = DummyVecEnv(
            [
                lambda: _PolicyEnv(
                    policy_obs_wrapepr.observation_space,
                    policy_obs_wrapepr.action_space,
                )
            ]
        )
        vec_normalize = VecNormalize.load(vec_normalize_path, vec_env)
        vec_normalize.training = False
        vec_normalize.norm_reward = False

    model = PPO.load(checkpoint_path, device=device)
    return model, vec_normalize


def build_policy_action_fn(
    *,
    base_env: gym.Env,
    task: str,
    policy_task: str | None,
    load_run: str | None,
    checkpoint: str | None,
    device: str,
    deterministic_policy: bool,
) -> Callable[[Any], Any]:
    """Build the action callback used for policy-controlled collection."""
    if load_run is None:
        raise ValueError(
            "--control policy requires --load-run so the SB3 checkpoint can be loaded. "
            "Pass the run timestamp under logs/sb3/<policy-task-folder>/, for example "
            "--load-run 2025-09-01_10-31-06."
        )

    resolved_policy_task = policy_task if policy_task is not None else task
    policy_cfg = parse_env_cfg(resolved_policy_task, device="cpu", headless=True)

    policy_action_manager = ActionManager(policy_cfg.actions, base_env.unwrapped)
    policy_action_space = policy_action_manager.space
    base_env_action_space = base_env.unwrapped.action_space
    if policy_action_space != base_env_action_space:
        raise ValueError(
            "The policy action space must match the collection environment action space. "
            f"--task {task!r} uses {base_env_action_space}; "
            f"--policy-task {resolved_policy_task!r} uses {policy_action_space}. "
            "Choose a policy trained with the same action configuration, or pass a compatible "
            "--policy-task."
        )

    policy_obs_manager = ObservationManager(policy_cfg.observations, cast(ManagerBasedEnv, base_env.unwrapped))
    policy_obs_wrapper = _PolicyObsWrapper(base_env, policy_obs_manager)

    model, vec_normalize = load_sb3_policy_model(
        task_name=resolved_policy_task,
        load_run=load_run,
        checkpoint=checkpoint,
        policy_obs_wrapepr=policy_obs_wrapper,
        device=device,
    )

    def _policy(obs: Any) -> Any:
        policy_obs = policy_obs_wrapper.compute_policy_obs()
        if vec_normalize is not None:
            policy_obs_space = policy_obs_wrapper.observation_space
            normalized_obs = vec_normalize.normalize_obs(_batch_observation(policy_obs, policy_obs_space))
            policy_obs = _unbatch_observation(normalized_obs, policy_obs_space)
        action, _states = model.predict(policy_obs, deterministic=deterministic_policy)
        return action

    return _policy
