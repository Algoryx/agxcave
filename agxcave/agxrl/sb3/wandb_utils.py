# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Weights & Biases integration utilities for SB3 training."""

import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


def setup_wandb_logging(
    project_name: str,
    experiment_name: str,
    config: Dict[str, Any],
    run_name: Optional[str] = None,
    tags: Optional[list] = None,
    log_dir: str | None = None,
):
    """Initialize Weights & Biases logging.

    Args:
        project_name: Name of the wandb project
        experiment_name: Name of the experiment (used as run name if run_name not provided)
        config: Configuration dictionary to log
        run_name: Optional custom run name
        tags: Optional list of tags for the run
        log_dir: Training run directory for local W&B files

    Returns:
        wandb run object or None if wandb not available
    """
    try:
        import wandb

        # Initialize wandb
        run = wandb.init(
            project=project_name, name=run_name or experiment_name, config=config, tags=tags, reinit=True, dir=log_dir
        )

        logger.info(f"Initialized wandb logging - Project: {project_name}, Run: {run.name}")
        return run

    except ImportError:
        logger.warning("wandb not installed. Install with: pip install wandb")
        return None
    except Exception as e:
        logger.warning(f"Failed to initialize wandb: {e}")
        return None


def get_wandb_callback(video_folder: str | None = None, video_interval: int = 2000):
    """Get the wandb callback for SB3 training.

    Args:
        video_folder: Path to folder containing training videos
        video_interval: Interval (in steps) between video uploads

    Returns:
        WandbCallback instance or None if not available
    """
    try:
        from stable_baselines3.common.callbacks import BaseCallback
        import wandb

        class WandbCallback(BaseCallback):
            """Enhanced wandb callback for SB3 with SafeRL-style batch logging."""

            def __init__(self, verbose: int = 0, video_folder: str | None = None, video_interval: int = 2000):
                super().__init__(verbose)
                self.episode_count = 0
                self.video_folder = video_folder
                self.video_interval = video_interval
                self.last_video_step = 0
                self.uploaded_videos = set()

                # Accumulation buffers for batch logging (SafeRL approach)
                self.rollout_count = 0
                self.accumulated_reward_terms = {}  # {term_name: [values]}
                self.rollout_episode_rewards = []  # Episodes completed this rollout
                self.rollout_episode_lengths = []  # Episode lengths this rollout
                self.rollout_episode_successes = []  # Episode successes this rollout

            def _on_step(self) -> bool:
                # Accumulate reward terms and extras from step info (don't log immediately)
                if len(self.locals.get("infos", [])) > 0:
                    # Collect reward terms and curriculum info from all environments this step
                    for info in self.locals["infos"]:
                        # Check if extras exists and accumulate all relevant data
                        if "extras" in info:
                            extras = info["extras"]
                            for key, value in extras.items():
                                # Log Step_Reward, Curriculum, Episode_Reward, Episode_Termination, and phase data
                                if key.startswith(
                                    ("Step_Reward/", "Curriculum/", "Episode_Reward/", "Episode_Termination/")
                                ) and isinstance(value, (int, float)):
                                    if key not in self.accumulated_reward_terms:
                                        self.accumulated_reward_terms[key] = []
                                    self.accumulated_reward_terms[key].append(value)
                                # Log phase tracking and reward component data
                                elif key.startswith(
                                    (
                                        "current_phase",
                                        "reward_phase",
                                        "current_rock_height",
                                        "readiness_total",
                                        "lift_reward_comp",
                                        "is_captured_flag",
                                        "curl_reward_comp",
                                        "bucket_curl",
                                        "heigth_rock_bucket_frame",
                                        "heigth_rock_world_frame",
                                        "y_rock_bucket_frame",
                                        "smooth_capture_score",
                                        "gated_lift_reward",
                                        "gated_curl_reward",
                                        "rock_local_y",
                                        "rock_local_z",
                                    )
                                ) and isinstance(value, (int, float, bool)):
                                    if key not in self.accumulated_reward_terms:
                                        self.accumulated_reward_terms[key] = []
                                    self.accumulated_reward_terms[key].append(float(value))

                        # Legacy support for direct reward/ keys
                        for key, value in info.items():
                            if key.startswith("reward/") and isinstance(value, (int, float)):
                                if key not in self.accumulated_reward_terms:
                                    self.accumulated_reward_terms[key] = []
                                self.accumulated_reward_terms[key].append(value)

                # Accumulate completed episodes (don't log immediately)
                if len(self.locals.get("infos", [])) > 0:
                    for info in self.locals["infos"]:
                        if "episode" in info:
                            ep_info = info["episode"]

                            # Extract reward information
                            if "r" in ep_info:  # Standard SB3 episode reward key
                                episode_reward = ep_info["r"]
                                episode_length = ep_info.get("l", 0)
                                episode_success = ep_info.get("success", 0)  # Extract success flag

                                # Store only in rollout-specific buffers
                                self.rollout_episode_rewards.append(episode_reward)
                                self.rollout_episode_lengths.append(episode_length)
                                self.rollout_episode_successes.append(episode_success)
                                self.episode_count += 1

                return True

            def _on_rollout_end(self) -> None:
                """Log ALL metrics together at rollout boundaries (SafeRL approach)."""
                if wandb.run is not None:
                    self.rollout_count += 1
                    rollout_log = {}

                    # 1. Log aggregated reward terms and curriculum info from this rollout
                    if self.accumulated_reward_terms:
                        for term_name, values in self.accumulated_reward_terms.items():
                            if values:
                                mean_value = sum(values) / len(values)
                                # Use the original key structure for better organization
                                if term_name.startswith("Step_Reward/"):
                                    rollout_log[term_name.replace("Step_Reward/", "reward_terms/")] = mean_value
                                elif term_name.startswith("Curriculum/"):
                                    rollout_log[term_name.lower()] = mean_value
                                elif term_name.startswith("Episode_Reward/"):
                                    rollout_log[term_name.replace("Episode_Reward/", "episode_rewards/")] = mean_value
                                elif term_name.startswith("Episode_Termination/"):
                                    rollout_log[term_name.replace("Episode_Termination/", "terminations/")] = mean_value
                                elif term_name.startswith(("current_phase", "reward_phase")):
                                    rollout_log[f"phases/{term_name}"] = mean_value
                                elif term_name.startswith(
                                    (
                                        "current_rock_height",
                                        "readiness_total",
                                        "lift_reward_comp",
                                        "is_captured_flag",
                                        "curl_reward_comp",
                                        "bucket_curl",
                                        "heigth_rock_bucket_frame",
                                        "heigth_rock_world_frame",
                                        "y_rock_bucket_frame",
                                        "smooth_capture_score",
                                        "gated_lift_reward",
                                        "gated_curl_reward",
                                        "rock_local_y",
                                        "rock_local_z",
                                    )
                                ):
                                    rollout_log[f"reward_components/{term_name}"] = mean_value
                                else:
                                    # Legacy reward/ keys
                                    rollout_log[f"reward_terms/{term_name.replace('reward/', '')}"] = mean_value

                    # 2. Log episodes completed during this rollout
                    if self.rollout_episode_rewards:
                        rollout_mean_reward = sum(self.rollout_episode_rewards) / len(self.rollout_episode_rewards)
                        rollout_mean_length = sum(self.rollout_episode_lengths) / len(self.rollout_episode_lengths)
                        rollout_success_rate = (
                            sum(self.rollout_episode_successes) / len(self.rollout_episode_successes)
                            if self.rollout_episode_successes
                            else 0.0
                        )
                        rollout_log.update(
                            {
                                "rollout/episodes_this_rollout": len(self.rollout_episode_rewards),
                                "rollout/ep_reward_mean": rollout_mean_reward,
                                "rollout/ep_length_mean": rollout_mean_length,
                                "rollout/success_rate": rollout_success_rate,
                            }
                        )

                    # 3. Log episode count only (rollout logs provide episode statistics)
                    rollout_log.update({"episode/total_count": self.episode_count})

                    # 4. Log training metrics from SB3
                    if hasattr(self.model, "logger") and self.model.logger is not None:
                        for key, value in self.model.logger.name_to_value.items():
                            if isinstance(value, (int, float)):
                                rollout_log[f"train/{key}"] = value

                    # 5. Log everything together with rollout count as step
                    if rollout_log:
                        wandb.log(rollout_log, step=self.rollout_count)

                    # 6. Handle video uploads
                    if (
                        self.video_folder is not None
                        and self.num_timesteps - self.last_video_step >= self.video_interval
                    ):
                        self._upload_latest_video()
                        self.last_video_step = self.num_timesteps

                    # 7. Clear rollout-specific buffers
                    self.accumulated_reward_terms.clear()
                    self.rollout_episode_rewards.clear()
                    self.rollout_episode_lengths.clear()
                    self.rollout_episode_successes.clear()

            def _upload_latest_video(self):
                """Upload the most recent video to wandb."""
                try:
                    import os
                    import glob

                    if self.video_folder is None or not os.path.exists(self.video_folder):
                        return

                    # Find the most recent video file
                    video_files = glob.glob(os.path.join(self.video_folder, "*.mp4"))
                    if not video_files:
                        return

                    # Get the most recent video that hasn't been uploaded
                    video_files.sort(key=os.path.getmtime, reverse=True)
                    for video_file in video_files:
                        if video_file not in self.uploaded_videos:
                            try:
                                wandb.log(
                                    {"training_video": wandb.Video(video_file, caption=f"Step {self.num_timesteps}")},
                                    step=self.num_timesteps,
                                )

                                self.uploaded_videos.add(video_file)
                                logger.info(f"Uploaded video to wandb: {os.path.basename(video_file)}")
                                break

                            except Exception as e:
                                logger.warning(f"Failed to upload video {video_file}: {e}")

                except Exception as e:
                    logger.warning(f"Error in video upload: {e}")

        return WandbCallback(video_folder=video_folder, video_interval=video_interval)

    except ImportError:
        logger.warning("wandb or stable-baselines3[extra] not available for WandbCallback")
        return None
