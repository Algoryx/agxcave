# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom callbacks for SB3 training."""

import logging
import os
import numpy as np
import gymnasium as gym
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

logger = logging.getLogger(__name__)


class VecNormalizeCheckpointCallback(BaseCallback):
    """Custom callback to save VecNormalize statistics with model checkpoints."""
    
    def __init__(self, save_freq: int, save_path: str,
                 name_prefix: str = "model_checkpoint", verbose: int = 1):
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
            if isinstance(self.model.env, VecNormalize):
                vec_normalize_path = f"{self.save_path}/vec_normalize_{self.num_timesteps}_steps.pkl"
                self.model.env.save(vec_normalize_path)
                if self.verbose > 0:
                    logger.info(f"Saved model checkpoint: {model_path}.zip")
                    logger.info(f"Saved VecNormalize stats: {vec_normalize_path}")
            else:
                if self.verbose > 0:
                    logger.info(f"Saved model checkpoint: {model_path}.zip")
                    
        return True


class RewardBreakdownCallback(BaseCallback):
    """Logs per-term reward breakdowns and curriculum values."""

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)

    @staticmethod
    def _short_curriculum_key(key: str) -> str:
        """Convert long framework curriculum keys into stdout-safe logger keys."""
        key = key.removeprefix("Curriculum/")

        replacements = {
            "velocity_progression": "vel_prog",
            "max_cmd_vel_fwd": "vx_fwd",
            "max_cmd_vel_bwd": "vx_bwd",
            "gait_cycle_time": "cycle_t",
            "range_expanded": "expanded",
        }

        parts = key.split("/")
        short_parts = [replacements.get(part, part) for part in parts]
        return "curr/" + "/".join(short_parts)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])

        finished_envs = 0
        reward_totals = {}
        reward_per_step_totals = {}

        curriculum_totals = {}
        curriculum_counts = {}

        for info in infos:
            episode = info.get("episode")
            if episode is not None:
                reward_keys = [k for k in episode.keys() if k.startswith("reward_")]
                if reward_keys:
                    finished_envs += 1
                    episode_length = max(1, int(episode.get("l", 1)))

                    for key in reward_keys:
                        term_name = key[len("reward_"):]
                        reward_value = float(episode[key])

                        reward_totals[term_name] = reward_totals.get(term_name, 0.0) + reward_value
                        reward_per_step_totals[term_name] = (
                            reward_per_step_totals.get(term_name, 0.0) + reward_value / episode_length
                        )

            extras = info.get("extras", {})
            for key, value in extras.items():
                if not key.startswith("Curriculum/"):
                    continue

                try:
                    curriculum_value = float(value)
                except (TypeError, ValueError):
                    continue

                logger_key = self._short_curriculum_key(key)
                curriculum_totals[logger_key] = curriculum_totals.get(logger_key, 0.0) + curriculum_value
                curriculum_counts[logger_key] = curriculum_counts.get(logger_key, 0) + 1

        if finished_envs > 0:
            for term_name, total in reward_totals.items():
                self.logger.record_mean(f"reward_components/{term_name}", total / finished_envs)

            for term_name, total in reward_per_step_totals.items():
                self.logger.record_mean(f"reward_components_per_step/{term_name}", total / finished_envs)

        for key, total in curriculum_totals.items():
            self.logger.record_mean(key, total / curriculum_counts[key])

        return True



class VideoEvalCallback(BaseCallback):
    """Custom callback to evaluate policy and save video recordings using AGX captureVideo during training."""
    
    def __init__(self,
                 task_name: str,
                 env_cfg,
                 eval_freq: int,
                 save_path: str,
                 n_eval_episodes: int = 1,
                 deterministic: bool = True,
                 verbose: int = 1,
                 force_headless: bool = False):
        super().__init__(verbose)
        self.task_name = task_name
        self.env_cfg = env_cfg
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
        has_display = os.environ.get('DISPLAY') is not None
        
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
    
    def _create_eval_env(self):
        """Create evaluation environment once for reuse."""
        if self.eval_env is not None:
            return  # Already created
            
        try:
            # Import required modules
            from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
            from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper
            
            # Create evaluation environment with GUI for video recording
            cfg = parse_env_cfg(self.task_name, device="cpu", headless=False, render_mode="human") 
            # Note: We'll set video capture per evaluation, not here
            base_env = gym.make(self.task_name, cfg=cfg, render_mode="human")
            wrapped_env = EpisodeStatsWrapper(base_env)
            self.eval_env = DummyVecEnv([lambda: wrapped_env])
            
            # Apply same normalization as training environment if needed
            if isinstance(self.model.env, VecNormalize):
                self.eval_env = VecNormalize(
                    self.eval_env,
                    training=False,
                    norm_obs=True,
                    norm_reward=False,
                    clip_obs=self.model.env.clip_obs,
                    gamma=self.model.env.gamma
                )
                self.eval_env.obs_rms = self.model.env.obs_rms
                self.eval_env.ret_rms = self.model.env.ret_rms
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
                result = subprocess.run(['pgrep', '-f', 'agxViewer'], capture_output=True, text=True)
                if result.returncode == 0:
                    agx_processes = len(result.stdout.strip().split('\n')) if result.stdout.strip() else 0
                    logger.warning(f"Found {agx_processes} existing agxViewer processes before evaluation")

                result = subprocess.run(['pgrep', '-f', 'AGX Dynamics'], capture_output=True, text=True)
                if result.returncode == 0:
                    agx_dyn_processes = len(result.stdout.strip().split('\n')) if result.stdout.strip() else 0
                    logger.warning(f"Found {agx_dyn_processes} existing AGX Dynamics processes before evaluation")
            except Exception as e:
                logger.debug(f"Could not check existing AGX processes: {e}")

        try:
            # Ensure video directory exists
            os.makedirs(self.video_dir, exist_ok=True)

            # For video recording, we need to create a new environment each time
            # because AGX video capture is configured at environment creation
            video_path = os.path.join(self.video_dir, f"eval_{self.num_timesteps}_steps")
            agx_args = ["--captureVideo", "1", "--videoName", video_path]

            # Import required modules
            from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
            from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper

            # Create temporary evaluation environment with video recording
            cfg = parse_env_cfg(self.task_name, device="cpu", headless=False, render_mode="human")
            logger.info(f"Creating environment with video capture: {video_path}")
            logger.info(f"AGX args: {agx_args}")
            base_env = gym.make(self.task_name, cfg=cfg, render_mode="human", agx_args=agx_args)
            wrapped_env = EpisodeStatsWrapper(base_env)
            temp_eval_env = DummyVecEnv([lambda: wrapped_env])
            logger.info("Environment created successfully for video recording")

            # Apply same normalization as training environment if needed
            if isinstance(self.model.env, VecNormalize):
                temp_eval_env = VecNormalize(
                    temp_eval_env,
                    training=False,
                    norm_obs=True,
                    norm_reward=False,
                    clip_obs=self.model.env.clip_obs,
                    gamma=self.model.env.gamma
                )
                temp_eval_env.obs_rms = self.model.env.obs_rms
                temp_eval_env.ret_rms = self.model.env.ret_rms
                temp_eval_env.training = False
                temp_eval_env.norm_reward = False

            # Run evaluation episodes
            episode_rewards = []

            for episode in range(self.n_eval_episodes):
                obs = temp_eval_env.reset()
                episode_reward = 0.0
                done = False

                while not done:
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
            if hasattr(base_env, 'close'):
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
                    result = subprocess.run(['pkill', '-f', 'agxViewer'], capture_output=True, timeout=1)
                    if result.returncode == 0:
                        logger.info("Successfully terminated agxViewer processes")
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                    pass

                try:
                    # Kill AGX Dynamics processes
                    result = subprocess.run(['pkill', '-f', 'AGX Dynamics'], capture_output=True, timeout=1)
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
                if 'temp_eval_env' in locals():
                    temp_eval_env.close()
                if 'base_env' in locals() and hasattr(base_env, 'close'):
                    base_env.close()

                # Force cleanup AGX processes even on error
                logger.info("Emergency cleanup: terminating AGX processes...")
                import subprocess
                import time
                time.sleep(0.1)
                try:
                    result = subprocess.run(['pkill', '-f', 'agxViewer'], capture_output=True, timeout=1)
                    if result.returncode == 0:
                        logger.info("Emergency: terminated agxViewer processes")
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                    pass
                try:
                    result = subprocess.run(['pkill', '-f', 'AGX Dynamics'], capture_output=True, timeout=1)
                    if result.returncode == 0:
                        logger.info("Emergency: terminated AGX Dynamics processes")
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                    pass

            except Exception as cleanup_error:
                logger.error(f"Error during emergency cleanup: {cleanup_error}")
            raise  # Re-raise the original exception
