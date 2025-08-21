# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with Stable Baselines3 for AGX Cave environments."""

import argparse
import contextlib
import signal
import sys
import multiprocessing as mp
import os
import torch
import numpy as np
import random
import gymnasium as gym
from datetime import datetime
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList, LogEveryNTimesteps
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecVideoRecorder

from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
import agxcave.agxtasks  # task registration

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with Stable-Baselines3 for AGX Cave.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="Rock-Capturing-v0", help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--log_interval", type=int, default=100_000, help="Log data every n timesteps.")
parser.add_argument("--checkpoint", type=str, default=None, help="Continue the training from checkpoint.")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--device", type=str, default="cpu", help="Device to run training on (cpu/cuda).")
parser.add_argument("--headless", action="store_true", default=True, help="Run in headless mode.")

# parse the arguments
args_cli = parser.parse_args()


def cleanup_pbar(*args):
    """
    A small helper to stop training and
    cleanup progress bar properly on ctrl+c
    """
    import gc

    tqdm_objects = [obj for obj in gc.get_objects() if "tqdm" in type(obj).__name__]
    for tqdm_object in tqdm_objects:
        if "tqdm_rich" in type(tqdm_object).__name__:
            tqdm_object.close()
    raise KeyboardInterrupt


# disable KeyboardInterrupt override
signal.signal(signal.SIGINT, cleanup_pbar)


class PolicyObsWrapper(gym.ObservationWrapper):
    """
    Extract the 'policy' field from a dict-observation environment.
    Works for plain gym.Env objects (non-vectorised).
    
    FIXED: Handles observation shape mismatch by ensuring proper dimensionality.
    """
    def __init__(self, env: gym.Env):
        super().__init__(env)
        assert isinstance(env.observation_space, gym.spaces.Dict), \
            "Underlying env must use Dict observations"

        # Get the policy observation space
        policy_space = env.observation_space["policy"]

        # Always flatten multi-dimensional policy observations for SB3 compatibility
        if hasattr(policy_space, 'shape') and len(policy_space.shape) > 1:
            from gymnasium.spaces import Box
            if isinstance(policy_space, Box):
                # Calculate the flattened size
                flat_size = np.prod(policy_space.shape)
                self.observation_space = Box(
                    low=np.full(flat_size, policy_space.low.min()),
                    high=np.full(flat_size, policy_space.high.max()),
                    shape=(flat_size,),
                    dtype=policy_space.dtype
                )
                self._needs_flatten = True
                self._original_shape = policy_space.shape
            else:
                self.observation_space = policy_space
                self._needs_flatten = False
        else:
            self.observation_space = policy_space
            self._needs_flatten = False

    def observation(self, observation):
        """Extract and properly reshape the policy observation."""
        policy_obs = observation["policy"]
        policy_obs = policy_obs.squeeze(0).cpu().numpy()        
        return policy_obs

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
class TrainingConfig:
    """Configuration class for PPO training parameters"""

    def __init__(self, args_cli):
        # Environment settings
        self.task_id = args_cli.task
        self.n_envs = args_cli.num_envs if args_cli.num_envs is not None else 10
        self.device = args_cli.device
        self.headless = args_cli.headless
        self.seed = args_cli.seed if args_cli.seed is not None else 42

        # Training settings
        self.max_iterations = args_cli.max_iterations
        self.total_timesteps = 2_000_000 if self.max_iterations is None else self.max_iterations * 2048 * self.n_envs
        self.learning_rate = 3e-4
        self.n_steps = 2048 // self.n_envs if self.n_envs > 0 else 2048
        # Calculate batch size to be a factor of n_steps * n_envs
        rollout_buffer_size = self.n_steps * self.n_envs
        # Find a good batch size that divides evenly into the rollout buffer
        if rollout_buffer_size >= 256:
            self.batch_size = 256
        elif rollout_buffer_size >= 128:
            self.batch_size = 128
        elif rollout_buffer_size >= 64:
            self.batch_size = 64
        else:
            self.batch_size = rollout_buffer_size
        self.n_epochs = 10
        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.clip_range = 0.2
        self.ent_coef = 0.01
        self.vf_coef = 0.5
        self.max_grad_norm = 0.5

        # Video recording
        self.video = args_cli.video
        self.video_length = args_cli.video_length
        self.video_interval = args_cli.video_interval

        # Logging and saving
        run_info = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_root_path = os.path.abspath(os.path.join("logs", "sb3", self.task_id))
        self.log_dir = os.path.join(log_root_path, run_info)
        self.model_save_path = self.log_dir
        self.tensorboard_log = self.log_dir

        # Callbacks
        self.eval_freq = 10_000
        self.checkpoint_freq = 1000
        self.log_interval = args_cli.log_interval

        # Checkpoint loading
        self.checkpoint = args_cli.checkpoint

        # Evaluation
        self.n_eval_episodes = 10
        self.eval_deterministic = True

        # Normalization settings
        self.normalize_input = True
        self.normalize_value = True
        self.clip_obs = 10.0

# ------------------------------------------------------------------
# Environment Factory
# ------------------------------------------------------------------
def make_env(rank: int, task: str, config: TrainingConfig):
    """
    Create a single environment for training.
    Each environment runs in its own process to avoid singleton conflicts.
    """
    def _init():
        # Configure environment for headless training
        cfg = parse_env_cfg(
            task, 
            device=config.device,
            headless=config.headless,
            render_mode="rgb_array" if config.video else None
        )

        # Create environment
        env = gym.make(task, cfg=cfg)

        # Use the corrected observation wrapper
        env = PolicyObsWrapper(env)

        #if config.video:
        #    video_folder = os.path.join(config.log_dir, "videos", "train")
        #    os.makedirs(video_folder, exist_ok=True)
        #    env = gym.wrappers.RecordVideo(
        #        env,
        #        video_folder=video_folder,
        #        step_trigger=lambda step: step % config.video_interval == 0,
        #        video_length=config.video_length,
        #        disable_logger=True
        #    )
#
        # Wrap with Monitor for episode statistics
        env = Monitor(env)

        # Set environment seed if provided
        if config.seed is not None:
            try:
                env.seed(config.seed + rank)
            except (AttributeError, NotImplementedError):
                # Some environments don't support seeding
                pass

        return env

    return _init


def dump_config_to_yaml(config_dict, filepath):
    """Helper function to dump configuration to YAML file."""
    import yaml
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, indent=2)

# ------------------------------------------------------------------
# Training Function
# ------------------------------------------------------------------
def main():
    """Main training function for PPO agent with AGX Cave environments."""
    
    # Set environment variables to help with CUDA issues
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Only use first GPU
    
    # randomly sample a seed if seed = -1
    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    # Handle CUDA device issues
    if args_cli.device == "cuda" or args_cli.device == "auto":
        try:
            if torch.cuda.is_available():
                # Check if we can actually use CUDA
                torch.cuda.init()
                device_count = torch.cuda.device_count()
                print(f"CUDA available with {device_count} device(s)")
                # Force to use device 0 if available
                if device_count > 0:
                    torch.cuda.set_device(0)
                    print(f"Using CUDA device 0")
                    device = "cuda:0"
                else:
                    print("No CUDA devices available, falling back to CPU")
                    device = "cpu"
            else:
                print("CUDA not available, using CPU")
                device = "cpu"
        except Exception as e:
            print(f"CUDA error: {e}")
            print("Falling back to CPU")
            device = "cpu"
    else:
        device = args_cli.device
    # Update the device in args_cli
    args_cli.device = device

    # Set multiprocessing start method
    mp.set_start_method("spawn", force=True)

    # Create configuration
    config = TrainingConfig(args_cli)

    # Create directories and logging setup
    print(f"[INFO] Logging experiment in directory: {config.log_dir}")
    print(f"Exact experiment name requested from command line: {os.path.basename(config.log_dir)}")
    
    os.makedirs(config.log_dir, exist_ok=True)
    os.makedirs(os.path.join(config.log_dir, "params"), exist_ok=True)

    # Save configuration
    agent_cfg = {
        "learning_rate": config.learning_rate,
        "n_steps": config.n_steps,
        "batch_size": config.batch_size,
        "n_epochs": config.n_epochs,
        "gamma": config.gamma,
        "gae_lambda": config.gae_lambda,
        "clip_range": config.clip_range,
        "ent_coef": config.ent_coef,
        "vf_coef": config.vf_coef,
        "max_grad_norm": config.max_grad_norm,
        "seed": config.seed,
        "normalize_input": config.normalize_input,
        "normalize_value": config.normalize_value,
        "clip_obs": config.clip_obs,
    }
    
    env_cfg = {
        "task_id": config.task_id,
        "n_envs": config.n_envs,
        "device": config.device,
        "headless": config.headless,
        "seed": config.seed,
    }

    # Dump configurations
    dump_config_to_yaml(env_cfg, os.path.join(config.log_dir, "params", "env.yaml"))
    dump_config_to_yaml(agent_cfg, os.path.join(config.log_dir, "params", "agent.yaml"))

    # Save command used to run the script
    command = " ".join(sys.argv)
    (Path(config.log_dir) / "command.txt").write_text(command)

    # Create vectorized training environment
    print(f"Creating {config.n_envs} parallel environments...")
    vec_env = SubprocVecEnv(
        [make_env(i, config.task_id, config) for i in range(config.n_envs)],
        start_method="spawn"
    )

    # wrap for video recording
    if config.video:
        print("[INFO] Recording videos during training.")
        vec_env = VecVideoRecorder(
            vec_env,
            video_folder=os.path.join(config.log_dir, "videos", "train"),
            record_video_trigger=lambda step: step % config.video_interval == 0,  # Correct parameter name
            video_length=config.video_length,
            name_prefix="training"
        )

    # Normalize observations and rewards
    if config.normalize_input:
        print("Wrapping environment with VecNormalize...")
        vec_env = VecNormalize(
            vec_env,
            training=True,
            norm_obs=config.normalize_input,
            norm_reward=config.normalize_value,
            clip_obs=config.clip_obs,
            clip_reward=np.inf,
            gamma=config.gamma
        )

    # Print observation space info for debugging
    print(f"Observation space: {vec_env.observation_space}")
    print(f"Action space: {vec_env.action_space}")

    # Create PPO model
    print(f"Creating PPO model on device: {device}...")
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=config.learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        n_epochs=config.n_epochs,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        ent_coef=config.ent_coef,
        vf_coef=config.vf_coef,
        max_grad_norm=config.max_grad_norm,
        verbose=1,
        tensorboard_log=config.tensorboard_log,
        device=device  # Use the verified device
    )

    # Load checkpoint if provided
    if config.checkpoint is not None:
        print(f"Loading checkpoint from {config.checkpoint}")
        model = model.load(config.checkpoint, vec_env, print_system_info=True)

    # Create callbacks
    print("Setting up callbacks...")

    # Checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=config.checkpoint_freq,
        save_path=config.log_dir,
        name_prefix="model",
        verbose=2
    )

    # Log callback
    log_callback = LogEveryNTimesteps(n_steps=config.log_interval)

    # Combine callbacks
    callbacks = [checkpoint_callback, log_callback]

    # Print training information
    print(f"\n{'='*50}")
    print(f"TRAINING CONFIGURATION")
    print(f"{'='*50}")
    print(f"Task: {config.task_id}")
    print(f"Number of environments: {config.n_envs}")
    print(f"Total timesteps: {config.total_timesteps:,}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Batch size: {config.batch_size}")
    print(f"PPO epochs: {config.n_epochs}")
    print(f"Gamma: {config.gamma}")
    print(f"Device: {model.device}")
    print(f"Log directory: {config.log_dir}")
    print(f"{'='*50}")

    # Start training
    print("\nStarting training...")
    with contextlib.suppress(KeyboardInterrupt):
        model.learn(
            total_timesteps=config.total_timesteps,
            callback=callbacks,
            tb_log_name="PPO_AGX_Training",
            progress_bar=True,
            log_interval=None,
        )

    # Save final model
    final_model_path = os.path.join(config.log_dir, "model")
    print(f"\nSaving final model to {final_model_path}...")
    model.save(final_model_path)
    print("Saving to:")
    print(f"{final_model_path}.zip")

    # Save VecNormalize statistics if used
    if isinstance(vec_env, VecNormalize):
        print("Saving normalization")
        vec_env.save(os.path.join(config.log_dir, "model_vecnormalize.pkl"))

    # Close environments
    print("Closing environments...")
    vec_env.close()

    print("\nTraining completed successfully!")
    print(f"\nTo view training progress, run:")
    print(f"tensorboard --logdir {config.tensorboard_log}")


if __name__ == "__main__":
    main()