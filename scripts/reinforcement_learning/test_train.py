import multiprocessing as mp
import os
import torch
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_util import make_vec_env
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
import agxcave.agxtasks  # task registration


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

        # Handle the observation space properly
        if hasattr(policy_space, 'shape') and len(policy_space.shape) > 1:
            # If the observation has multiple dimensions, flatten it
            from gymnasium.spaces import Box
            if isinstance(policy_space, Box):
                # Calculate the flattened size
                flat_size = np.prod(policy_space.shape)
                self.observation_space = Box(
                    low=policy_space.low.flatten(),
                    high=policy_space.high.flatten(),
                    shape=(flat_size,),
                    dtype=policy_space.dtype
                )
            else:
                self.observation_space = policy_space
        else:
            self.observation_space = policy_space

    def observation(self, observation):
        """Extract and properly reshape the policy observation."""
        policy_obs = observation["policy"]

        # Handle shape mismatch by ensuring proper dimensionality
        if isinstance(policy_obs, np.ndarray):
            # If observation has extra dimensions, reshape appropriately
            if len(policy_obs.shape) > 1:
                # Flatten the observation to match expected shape
                policy_obs = policy_obs.flatten()

        return policy_obs


# Alternative wrapper using squeeze for specific dimension handling
class PolicyObsWrapperSqueeze(gym.ObservationWrapper):
    """
    Alternative wrapper that uses squeeze to handle dimension reduction.
    """
    def __init__(self, env: gym.Env):
        super().__init__(env)
        assert isinstance(env.observation_space, gym.spaces.Dict), \
            "Underlying env must use Dict observations"

        policy_space = env.observation_space["policy"]

        # Create a new space with reduced dimensions
        if hasattr(policy_space, 'shape') and len(policy_space.shape) > 1:
            from gymnasium.spaces import Box
            if isinstance(policy_space, Box):
                # Remove trailing dimensions of size 1
                new_shape = tuple(dim for dim in policy_space.shape if dim > 1)
                if not new_shape:  # If all dimensions were 1
                    new_shape = (1,)

                self.observation_space = Box(
                    low=policy_space.low.squeeze(),
                    high=policy_space.high.squeeze(),
                    shape=new_shape,
                    dtype=policy_space.dtype
                )
            else:
                self.observation_space = policy_space
        else:
            self.observation_space = policy_space

    def observation(self, observation):
        """Extract and squeeze the policy observation."""
        policy_obs = observation["policy"]
        
        squeezed = policy_obs.squeeze()
        # Ensure we maintain at least 1D
        if squeezed.ndim == 0:
            squeezed = squeezed.reshape(1)
        policy_obs = squeezed
            

        return policy_obs


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
class TrainingConfig:
    """Configuration class for PPO training parameters"""

    # Environment settings
    task_id = "Rock-Capturing-v0"
    n_envs = 10

    # Training settings
    total_timesteps = 2_000_000
    learning_rate = 3e-4
    n_steps = 2048 // 10  # Adjust for number of environments
    batch_size = 64
    n_epochs = 10
    gamma = 0.99
    gae_lambda = 0.95
    clip_range = 0.2
    ent_coef = 0.01
    vf_coef = 0.5
    max_grad_norm = 0.5

    # Logging and saving
    log_dir = "./logs"
    model_save_path = "./models"
    tensorboard_log = "./tensorboard_logs"

    # Callbacks
    eval_freq = 10_000
    checkpoint_freq = 50_000

    # Evaluation
    n_eval_episodes = 10
    eval_deterministic = True

# ------------------------------------------------------------------
# Environment Factory
# ------------------------------------------------------------------
def make_env(rank: int, task: str, seed: int = 0):
    """
    Create a single environment for training.
    Each environment runs in its own process to avoid singleton conflicts.
    """
    def _init():
        # Configure environment for headless training
        cfg = parse_env_cfg(
            task, 
            device="cpu",
            headless=True,          # Essential for parallel training
            render_mode=None        # No rendering in worker processes
        )

        # Create environment
        env = gym.make(task, cfg=cfg)

        # FIXED: Use the corrected observation wrapper
        env = PolicyObsWrapper(env)  # Use the fixed wrapper

        # Wrap with Monitor for episode statistics
        env = Monitor(env)

        # Note: removed seed setting as it's not working in current version
        return env

    return _init

# ------------------------------------------------------------------
# Training Function
# ------------------------------------------------------------------
def train_ppo_agent():
    """Main training function for PPO agent"""

    # Set multiprocessing start method
    mp.set_start_method("spawn", force=True)

    # Create configuration
    config = TrainingConfig()

    # Create directories
    os.makedirs(config.log_dir, exist_ok=True)
    os.makedirs(config.model_save_path, exist_ok=True)
    os.makedirs(config.tensorboard_log, exist_ok=True)

    # Create vectorized training environment
    print(f"Creating {config.n_envs} parallel environments...")
    vec_env = SubprocVecEnv(
        [make_env(i, config.task_id, seed=42) for i in range(config.n_envs)],
        start_method="spawn"
    )

    # Normalize observations and rewards
    print("Wrapping environment with VecNormalize...")
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=config.gamma
    )

    # Create evaluation environment (single environment)
    print("Creating evaluation environment...")
    eval_env = SubprocVecEnv(
        [make_env(0, config.task_id, seed=123)],
        start_method="spawn"
    )
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,  # Don't normalize rewards for evaluation
        training=False      # Don't update running statistics
    )

    # Print observation space info for debugging
    print(f"Observation space: {vec_env.observation_space}")
    print(f"Single observation space: {vec_env.observation_space}")

    # Create PPO model
    print("Creating PPO model...")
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
        device="auto"  # Use GPU if available
    )

    # Create callbacks
    print("Setting up callbacks...")

    # Evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=config.model_save_path,
        log_path=config.log_dir,
        eval_freq=config.eval_freq,
        n_eval_episodes=config.n_eval_episodes,
        deterministic=config.eval_deterministic,
        render=False,
        verbose=1
    )

    # Checkpoint callback
    checkpoint_callback = CheckpointCallback(
        save_freq=config.checkpoint_freq,
        save_path=config.model_save_path,
        name_prefix="ppo_checkpoint",
        save_replay_buffer=False,
        save_vecnormalize=True
    )

    # Combine callbacks
    callback_list = CallbackList([eval_callback, checkpoint_callback])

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
    print(f"{'='*50}")

    # Start training
    print("\nStarting training...")
    try:
        model.learn(
            total_timesteps=config.total_timesteps,
            callback=callback_list,
            tb_log_name="PPO_AGX_Training",
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")

    # Save final model
    final_model_path = os.path.join(config.model_save_path, "final_model")
    print(f"\nSaving final model to {final_model_path}...")
    model.save(final_model_path)

    # Save VecNormalize statistics
    vec_normalize_path = os.path.join(config.model_save_path, "vec_normalize")
    print(f"Saving VecNormalize statistics to {vec_normalize_path}...")
    vec_env.save(vec_normalize_path)

    # Close environments
    print("Closing environments...")
    vec_env.close()
    eval_env.close()

    print("\nTraining completed successfully!")
    print(f"\nTo view training progress, run:")
    print(f"tensorboard --logdir {config.tensorboard_log}")
    print(f"\nBest model saved at: {config.model_save_path}/best_model.zip")
    print(f"Final model saved at: {final_model_path}.zip")

if __name__ == "__main__":
    train_ppo_agent()