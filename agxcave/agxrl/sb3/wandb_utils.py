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
    tags: Optional[list] = None
):
    """Initialize Weights & Biases logging.
    
    Args:
        project_name: Name of the wandb project
        experiment_name: Name of the experiment (used as run name if run_name not provided)
        config: Configuration dictionary to log
        run_name: Optional custom run name
        tags: Optional list of tags for the run
        
    Returns:
        wandb run object or None if wandb not available
    """
    try:
        import wandb
        
        # Initialize wandb
        run = wandb.init(
            project=project_name,
            name=run_name or experiment_name,
            config=config,
            tags=tags,
            reinit=True
        )
        
        logger.info(f"Initialized wandb logging - Project: {project_name}, Run: {run.name}")
        return run
        
    except ImportError:
        logger.warning("wandb not installed. Install with: pip install wandb")
        return None
    except Exception as e:
        logger.warning(f"Failed to initialize wandb: {e}")
        return None


def get_wandb_callback(video_folder: str = None, video_interval: int = 2000):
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
            """Enhanced wandb callback for SB3 with reward tracking and video upload."""
            
            def __init__(self, verbose: int = 0, video_folder: str = None, video_interval: int = 2000):
                super().__init__(verbose)
                self.episode_rewards = []
                self.episode_lengths = []
                self.episode_count = 0
                self.video_folder = video_folder
                self.video_interval = video_interval
                self.last_video_step = 0
                self.uploaded_videos = set()  # Track uploaded videos to avoid duplicates
            
            def _on_step(self) -> bool:
                # Check for completed episodes and log reward info
                if len(self.locals.get("infos", [])) > 0:
                    for info in self.locals["infos"]:
                        if "episode" in info:
                            ep_info = info["episode"]
                            
                            # Extract reward information
                            if "r" in ep_info:  # Standard SB3 episode reward key
                                episode_reward = ep_info["r"]
                                episode_length = ep_info.get("l", 0)
                                
                                self.episode_rewards.append(episode_reward)
                                self.episode_lengths.append(episode_length)
                                self.episode_count += 1
                                
                                # Log individual episode metrics
                                wandb.log({
                                    "episode/reward": episode_reward,
                                    "episode/length": episode_length,
                                    "episode/count": self.episode_count
                                }, step=self.num_timesteps)
                            
                            # Log custom reward components if available
                            for key, value in ep_info.items():
                                if key.startswith("reward_") and isinstance(value, (int, float)):
                                    wandb.log({f"episode/{key}": value}, step=self.num_timesteps)
                                elif key in ["total_reward", "episode_time"] and isinstance(value, (int, float)):
                                    wandb.log({f"episode/{key}": value}, step=self.num_timesteps)
                
                return True
            
            def _on_rollout_end(self) -> None:
                """Log aggregated metrics at the end of each rollout."""
                if wandb.run is not None:
                    # Log mean reward over recent episodes
                    if len(self.episode_rewards) > 0:
                        recent_rewards = self.episode_rewards[-100:]  # Last 100 episodes
                        recent_lengths = self.episode_lengths[-100:]
                        
                        wandb.log({
                            "rollout/ep_rew_mean": sum(recent_rewards) / len(recent_rewards),
                            "rollout/ep_len_mean": sum(recent_lengths) / len(recent_lengths) if recent_lengths else 0,
                            "rollout/episodes_total": self.episode_count
                        }, step=self.num_timesteps)
                    
                    # Upload videos periodically based on video_interval
                    if (self.video_folder is not None and 
                        self.num_timesteps - self.last_video_step >= self.video_interval):
                        self._upload_latest_video()
                        self.last_video_step = self.num_timesteps
                    
                    # Log standard SB3 training metrics
                    if hasattr(self.model, 'logger') and self.model.logger is not None:
                        for key, value in self.model.logger.name_to_value.items():
                            if isinstance(value, (int, float)):
                                wandb.log({f"train/{key}": value}, step=self.num_timesteps)
            
            def _upload_latest_video(self):
                """Upload the most recent video to wandb."""
                try:
                    import os
                    import glob
                    
                    if not os.path.exists(self.video_folder):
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
                                wandb.log({
                                    "training_video": wandb.Video(video_file, caption=f"Step {self.num_timesteps}")
                                }, step=self.num_timesteps)
                                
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