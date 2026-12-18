# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom callbacks for SB3 training."""

import copy
import logging
import os
from itertools import compress

import gymnasium as gym
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import HumanOutputFormat
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from agxcave.agxenvs import ManagerBasedEnvCfg

logger = logging.getLogger(__name__)


class VecNormalizeCheckpointCallback(BaseCallback):
    """Custom callback to save VecNormalize statistics with model checkpoints."""

    def __init__(self, save_freq: int, save_path: str, name_prefix: str = "model_checkpoint", verbose: int = 1):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.name_prefix = name_prefix

    def _on_step(self) -> bool:
        if self.num_timesteps % self.save_freq == 0:
            # Save model checkpoint
            model_path = f"{self.save_path}/{self.name_prefix}_{self.num_timesteps}_steps"
            self.model.save(model_path)

            # Save VecNormalize statistics if used
            vec_normalize = self.model.get_vec_normalize_env()
            if vec_normalize is not None:
                vec_normalize_path = f"{self.save_path}/vec_normalize_{self.num_timesteps}_steps.pkl"
                vec_normalize.save(vec_normalize_path)
                if self.verbose > 0:
                    logger.info(f"Saved model checkpoint: {model_path}.zip")
                    logger.info(f"Saved VecNormalize stats: {vec_normalize_path}")
            else:
                if self.verbose > 0:
                    logger.info(f"Saved model checkpoint: {model_path}.zip")

        return True


class RewardBreakdownCallback(BaseCallback):
    """Log full metric names, expanding human-readable columns only as needed."""

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)

    def _record_mean(self, key: str, value: float) -> None:
        # SB3's default console width can truncate distinct curriculum/reward
        # names to the same text and abort training. Keep full names in every
        # backend and widen only human-readable outputs to fit our metrics.
        group, separator, name = key.partition("/")
        # HumanOutputFormat displays the group separately and indents the name.
        width = max(len(group) + 1, len(name) + 3) if separator else len(key)
        for output in self.logger.output_formats:
            if isinstance(output, HumanOutputFormat):
                output.max_length = max(output.max_length, width)
        self.logger.record_mean(key, value)

    def _on_step(self) -> bool:
        # There will be one info and done for each vectorized environment.
        # We only collect statistics at the end of each episode (done=true).
        for info in compress(self.locals["infos"], self.locals["dones"]):
            # The EpisodeStatsWrapper adds the episode metadata if stepping the environment
            # returns a done or truncated state. Otherwise the episode metadata is None.
            episode = info.get("episode")

            # EpisodeStatsWrapper has already aggregated the reward for each step in the episode.
            reward_keys = [k for k in episode.keys() if k.startswith("reward_")]

            for key in reward_keys:
                term_name = key[len("reward_") :]
                reward_value = float(episode[key])
                episode_length = max(1, int(episode.get("l", 1)))

                # Log the episode reward. (Multiple episodes finnishing in the same
                # log dump interval are automatically averaged by `record_mean`.)
                self._record_mean(f"episode_reward/{term_name}", reward_value)

                # Log the per step reward. This is useful for comparing episodes of different lengths.
                self._record_mean(f"episode_reward_per_step/{term_name}", reward_value / episode_length)

            extras = info.get("extras", {})
            for key, value in ((key, value) for key, value in extras.items() if key.startswith("Curriculum/")):
                curriculum_value = float(value)
                self._record_mean(key, curriculum_value)

        return True


class VideoEvalCallback(BaseCallback):
    """Custom callback to evaluate policy and save video recordings using AGX captureVideo during training."""

    def __init__(
        self,
        task_name: str,
        env_cfg: ManagerBasedEnvCfg,
        eval_freq: int,
        save_path: str,
        n_eval_episodes: int = 1,
        deterministic: bool = True,
        verbose: int = 1,
        force_headless: bool = False,
        obs_groups: dict | None = None,
        policy: str | None = None,
    ):
        super().__init__(verbose)
        self.task_name = task_name
        self.env_cfg = env_cfg
        self.obs_groups = obs_groups
        self.policy = policy
        self.eval_freq = eval_freq
        self.save_path = save_path
        self.n_eval_episodes = n_eval_episodes
        self.deterministic = deterministic
        self.eval_count = 0
        self.force_headless = force_headless
        self.eval_env = None  # Reusable evaluation environment

        # Create video directory
        self.video_dir = os.path.join(save_path, "training_videos")
        os.makedirs(self.video_dir, exist_ok=True)

        # Simple logic: skip videos if no DISPLAY available (cluster), otherwise use GUI for videos
        has_display = os.environ.get("DISPLAY") is not None

        if not has_display:
            # No display available (cluster) - skip videos
            self.skip_videos = True
            if verbose > 0:
                logger.info("Skipping video recording: no DISPLAY environment (cluster mode)")
        else:
            # Display available (local computer) - use GUI for videos
            self.skip_videos = False
            if verbose > 0:
                logger.info("Video recording enabled with GUI (local mode)")

    def _create_eval_cfg(self) -> ManagerBasedEnvCfg:
        """Apply the task profile to an independent copy of the resolved run config."""
        # ConfigBase.copy() reruns task initialization and can overwrite run overrides.
        cfg = copy.deepcopy(self.env_cfg)
        cfg.play_mode()
        cfg.sim.headless = False
        cfg.sim.render_interval = max(1, cfg.sim.render_interval)
        return cfg

    def _create_eval_env(self):
        """Create evaluation environment once for reuse."""
        if self.eval_env is not None:
            return  # Already created

        try:
            from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper

            # Create evaluation environment with GUI for video recording
            cfg = self._create_eval_cfg()
            # Note: We'll set video capture per evaluation, not here
            base_env = gym.make(self.task_name, cfg=cfg, render_mode="human")
            wrapped_env = EpisodeStatsWrapper(base_env, obs_groups=self.obs_groups, policy=self.policy)
            self.eval_env = DummyVecEnv([lambda: wrapped_env])

            # Apply same normalization as training environment if needed
            vec_normalize = self.model.get_vec_normalize_env()
            if vec_normalize is not None:
                self.eval_env = VecNormalize(
                    self.eval_env,
                    training=False,
                    norm_obs=vec_normalize.norm_obs,
                    norm_reward=False,
                    clip_obs=vec_normalize.clip_obs,
                    gamma=vec_normalize.gamma,
                    norm_obs_keys=vec_normalize.norm_obs_keys,
                )
                if vec_normalize.norm_obs:
                    self.eval_env.obs_rms = vec_normalize.obs_rms
                self.eval_env.ret_rms = vec_normalize.ret_rms
                self.eval_env.training = False
                self.eval_env.norm_reward = False

            if self.verbose > 0:
                logger.info("Created reusable evaluation environment")

        except Exception as e:
            logger.error(f"Failed to create evaluation environment: {e}")
            self.eval_env = None

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq == 0:
            if self.skip_videos:
                if self.verbose > 0:
                    logger.info(f"Skipping video evaluation at step {self.num_timesteps}")
                return True
            else:
                self._evaluate_and_record()
        return True

    def _evaluate_and_record(self):
        """Evaluate the model and record video using AGX captureVideo."""
        self.eval_count += 1

        if self.verbose > 0:
            logger.info(f"Starting video evaluation #{self.eval_count} at step {self.num_timesteps}")

            # Check for existing AGX processes before starting
            try:
                import subprocess

                result = subprocess.run(["pgrep", "-f", "agxViewer"], capture_output=True, text=True)
                if result.returncode == 0:
                    agx_processes = len(result.stdout.strip().split("\n")) if result.stdout.strip() else 0
                    logger.warning(f"Found {agx_processes} existing agxViewer processes before evaluation")

                result = subprocess.run(["pgrep", "-f", "AGX Dynamics"], capture_output=True, text=True)
                if result.returncode == 0:
                    agx_dyn_processes = len(result.stdout.strip().split("\n")) if result.stdout.strip() else 0
                    logger.warning(f"Found {agx_dyn_processes} existing AGX Dynamics processes before evaluation")
            except Exception as e:
                logger.debug(f"Could not check existing AGX processes: {e}")

        base_env = None
        temp_eval_env = None
        try:
            # Ensure video directory exists
            os.makedirs(self.video_dir, exist_ok=True)

            # For video recording, we need to create a new environment each time
            # because AGX video capture is configured at environment creation
            video_path = os.path.join(self.video_dir, f"eval_{self.num_timesteps}_steps")
            agx_args = ["--captureVideo", "1", "--videoName", video_path]

            # Import required modules
            from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper

            # Create temporary evaluation environment with video recording
            cfg = self._create_eval_cfg()
            logger.info(f"Creating environment with video capture: {video_path}")
            logger.info(f"AGX args: {agx_args}")
            base_env = gym.make(self.task_name, cfg=cfg, render_mode="human", agx_args=agx_args)
            wrapped_env = EpisodeStatsWrapper(base_env, obs_groups=self.obs_groups, policy=self.policy)
            temp_eval_env = DummyVecEnv([lambda: wrapped_env])
            logger.info("Environment created successfully for video recording")

            # Apply same normalization as training environment if needed
            vec_normalize = self.model.get_vec_normalize_env()
            if vec_normalize is not None:
                temp_eval_env = VecNormalize(
                    temp_eval_env,
                    training=False,
                    norm_obs=vec_normalize.norm_obs,
                    norm_reward=False,
                    clip_obs=vec_normalize.clip_obs,
                    gamma=vec_normalize.gamma,
                    norm_obs_keys=vec_normalize.norm_obs_keys,
                )
                if vec_normalize.norm_obs:
                    temp_eval_env.obs_rms = vec_normalize.obs_rms
                temp_eval_env.ret_rms = vec_normalize.ret_rms
                temp_eval_env.training = False
                temp_eval_env.norm_reward = False

            # Run evaluation episodes
            episode_rewards = []

            for episode in range(self.n_eval_episodes):
                obs = temp_eval_env.reset()
                episode_reward = 0.0
                done = False

                while not done:
                    if isinstance(obs, tuple):
                        raise TypeError("Video evaluation does not support tuple observations")
                    action, _states = self.model.predict(obs, deterministic=self.deterministic)
                    obs, reward, done, info = temp_eval_env.step(action)

                    if isinstance(reward, np.ndarray):
                        reward = reward[0]
                    if isinstance(done, np.ndarray):
                        done = done[0]

                    episode_reward += reward

                episode_rewards.append(episode_reward)

            mean_reward = np.mean(episode_rewards)

            if self.verbose > 0:
                logger.info(f"Eval #{self.eval_count}: Mean reward: {mean_reward:.3f}")

                # Check if video file was created
                video_file_mp4 = f"{video_path}.mp4"
                if os.path.exists(video_file_mp4):
                    video_size = os.path.getsize(video_file_mp4)
                    logger.info(f"AGX video saved to: {video_file_mp4} (size: {video_size} bytes)")
                else:
                    logger.warning(f"AGX video file not found: {video_file_mp4}")
                    # Check for other possible video files
                    import glob

                    possible_videos = glob.glob(f"{video_path}*")
                    if possible_videos:
                        logger.info(f"Found alternative video files: {possible_videos}")
                    else:
                        logger.error("No video files found with the expected pattern")

            # Close the environment first
            logger.info("Closing evaluation environment...")
            temp_eval_env.close()
            if hasattr(base_env, "close"):
                base_env.close()
            logger.info("Environment closed, starting AGX cleanup...")

            # Force cleanup AGX processes to prevent accumulation of simulation sessions
            try:
                import subprocess
                import time

                # Give AGX a moment to start cleanup
                time.sleep(0.2)

                # Kill AGX-related processes but be more specific to avoid killing the main training
                logger.info("Cleaning up AGX processes...")
                try:
                    # Kill agxViewer processes that might be left from video recording
                    result = subprocess.run(["pkill", "-f", "agxViewer"], capture_output=True, timeout=1)
                    if result.returncode == 0:
                        logger.info("Successfully terminated agxViewer processes")
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                    pass

                try:
                    # Kill AGX Dynamics processes
                    result = subprocess.run(["pkill", "-f", "AGX Dynamics"], capture_output=True, timeout=1)
                    if result.returncode == 0:
                        logger.info("Successfully terminated AGX Dynamics processes")
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                    pass

                # Force garbage collection
                import gc

                gc.collect()

                # Brief pause for cleanup
                time.sleep(0.3)

            except Exception as cleanup_error:
                logger.warning(f"Error during AGX cleanup: {cleanup_error}")

        except Exception as e:
            logger.error(f"Error during video evaluation: {e}")
            # Ensure cleanup happens even on error
            try:
                if temp_eval_env is not None:
                    temp_eval_env.close()
                if base_env is not None and hasattr(base_env, "close"):
                    base_env.close()

                # Force cleanup AGX processes even on error
                logger.info("Emergency cleanup: terminating AGX processes...")
                import subprocess
                import time

                time.sleep(0.1)
                try:
                    result = subprocess.run(["pkill", "-f", "agxViewer"], capture_output=True, timeout=1)
                    if result.returncode == 0:
                        logger.info("Emergency: terminated agxViewer processes")
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                    pass
                try:
                    result = subprocess.run(["pkill", "-f", "AGX Dynamics"], capture_output=True, timeout=1)
                    if result.returncode == 0:
                        logger.info("Emergency: terminated AGX Dynamics processes")
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                    pass

            except Exception as cleanup_error:
                logger.error(f"Error during emergency cleanup: {cleanup_error}")
            raise  # Re-raise the original exception
