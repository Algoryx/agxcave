# Karam Daaboul | daaboul@fzi.de

"""
Training script for SB3 PPO with Weights & Biases sweep support for environment configuration.

This script integrates with wandb sweeps for hyperparameter optimization of environment parameters.
It can be used standalone or as part of a wandb sweep.

Usage:
    # Standalone training
    python train_sweep.py --task ExcavatorRockCapturing-v0 --num-envs 512

    # With wandb sweep
    wandb sweep sweeps/env_sweep.yaml
    wandb agent SWEEP_ID
"""

import argparse
import multiprocessing as mp
import os
import sys
from hydra.utils import to_absolute_path
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import VecNormalize

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Sweep integration disabled.")

from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxrl.sb3 import (
    add_sb3_args as _add_shared_sb3_args,
    get_task_and_clean_args,
    create_sb3_env,
    setup_training_directory,
    training_hydra_output,
    Sb3VecEnvWrapper,
    setup_wandb_logging,
    get_wandb_callback,
    VecNormalizeCheckpointCallback,
)
import agxcave.agxtasks  # noqa: F401 - task registration


def add_sb3_args(parser):
    """Add SB3 arguments, extending the shared set with the sweep-specific --total-timesteps flag."""
    _add_shared_sb3_args(parser)
    parser.add_argument("--total-timesteps", type=int, default=None, help="Total timesteps to train")


def add_env_sweep_args(parser):
    """Add environment configuration parameters for wandb sweeps."""
    env_group = parser.add_argument_group("environment", "Environment configuration parameters for sweeps")

    # Simulation parameters
    env_group.add_argument("--sim_dt", type=float, help="Simulation timestep")
    env_group.add_argument("--decimation", type=int, help="Control decimation")

    # Environment parameters
    env_group.add_argument("--episode_length_s", type=float, help="Episode length in seconds")
    env_group.add_argument("--num_envs_sweep", type=int, help="Number of environments (for sweep)")

    # New reward weights based on rock_capturing_cfg.py
    env_group.add_argument("--excavation_weight", type=float, help="Main excavation reward weight")
    env_group.add_argument("--fast_movement_penalty_weight", type=float, help="Fast movement penalty weight")
    env_group.add_argument("--too_deep_penalty_weight", type=float, help="Too deep penalty weight")
    env_group.add_argument("--base_reward_weight", type=float, help="Base reward weight")

    # ExcavationReward parameters
    env_group.add_argument("--approach_threshold", type=float, help="Distance threshold for grasping")
    env_group.add_argument("--lift_height", type=float, help="Height threshold for lifting phase")
    env_group.add_argument("--transport_threshold", type=float, help="Distance threshold for task completion")

    # ExcavationReward internal parameters
    env_group.add_argument("--approach_tanh_scale", type=float, help="Tanh scaling for approach reward")
    env_group.add_argument("--lift_reward_min_height", type=float, help="Min height for lift reward clamp")
    env_group.add_argument("--lift_reward_max_height", type=float, help="Max height for lift reward clamp")
    env_group.add_argument("--lift_reward_scale", type=float, help="Scaling factor for lift reward")
    env_group.add_argument("--transport_tanh_scale", type=float, help="Tanh scaling for transport reward")
    env_group.add_argument("--success_bonus", type=float, help="Success completion bonus")

    # Other reward parameters
    env_group.add_argument("--velocity_threshold", type=float, help="Velocity threshold for fast movement penalty")
    env_group.add_argument("--penalty_scale", type=float, help="Penalty scaling factor")
    env_group.add_argument("--depth_threshold", type=float, help="Bucket depth limit")


_REWARD_MAPPINGS = {
    "excavation_weight": "excavation",
    "fast_movement_penalty_weight": "fast_movement_penalty",
    "too_deep_penalty_weight": "too_deep_penalty",
    "base_reward_weight": "base_reward",
}

_EXCAVATION_PARAM_MAPPINGS = {
    "approach_threshold": "approach_threshold",
    "lift_height": "lift_height",
    "transport_threshold": "transport_threshold",
    "approach_tanh_scale": "approach_tanh_scale",
    "lift_reward_min_height": "lift_reward_min_height",
    "lift_reward_max_height": "lift_reward_max_height",
    "lift_reward_scale": "lift_reward_scale",
    "transport_tanh_scale": "transport_tanh_scale",
    "success_bonus": "success_bonus",
}


def update_env_config_from_wandb(env_cfg, args_cli):
    """Update environment configuration with wandb sweep parameters."""
    if wandb is None or wandb.run is None:
        return env_cfg

    wandb_config = dict(wandb.config)

    # Update simulation parameters
    if "sim_dt" in wandb_config and wandb_config["sim_dt"] is not None:
        env_cfg.sim.dt = wandb_config["sim_dt"]
    if "decimation" in wandb_config and wandb_config["decimation"] is not None:
        env_cfg.decimation = wandb_config["decimation"]

    # Update environment parameters
    if "episode_length_s" in wandb_config and wandb_config["episode_length_s"] is not None:
        env_cfg.episode_length_s = wandb_config["episode_length_s"]
    if "num_envs_sweep" in wandb_config and wandb_config["num_envs_sweep"] is not None:
        env_cfg.scene.num_envs = wandb_config["num_envs_sweep"]

    # Update new reward weights if they exist in the environment config
    if hasattr(env_cfg, "rewards"):
        for param_name, reward_name in _REWARD_MAPPINGS.items():
            if param_name in wandb_config and wandb_config[param_name] is not None:
                if hasattr(env_cfg.rewards, reward_name):
                    getattr(env_cfg.rewards, reward_name).weight = wandb_config[param_name]

        # Update ExcavationReward parameters
        if hasattr(env_cfg.rewards, "excavation"):
            for param_name, param_key in _EXCAVATION_PARAM_MAPPINGS.items():
                if param_name in wandb_config and wandb_config[param_name] is not None:
                    if hasattr(env_cfg.rewards.excavation, "params") and param_key in env_cfg.rewards.excavation.params:
                        env_cfg.rewards.excavation.params[param_key] = wandb_config[param_name]

        # Update other reward parameters
        if hasattr(env_cfg.rewards, "fast_movement_penalty"):
            if "velocity_threshold" in wandb_config and wandb_config["velocity_threshold"] is not None:
                if (
                    hasattr(env_cfg.rewards.fast_movement_penalty, "params")
                    and "velocity_threshold" in env_cfg.rewards.fast_movement_penalty.params
                ):
                    env_cfg.rewards.fast_movement_penalty.params["velocity_threshold"] = wandb_config[
                        "velocity_threshold"
                    ]
            if "penalty_scale" in wandb_config and wandb_config["penalty_scale"] is not None:
                if (
                    hasattr(env_cfg.rewards.fast_movement_penalty, "params")
                    and "penalty_scale" in env_cfg.rewards.fast_movement_penalty.params
                ):
                    env_cfg.rewards.fast_movement_penalty.params["penalty_scale"] = wandb_config["penalty_scale"]

        if hasattr(env_cfg.rewards, "too_deep_penalty"):
            if "depth_threshold" in wandb_config and wandb_config["depth_threshold"] is not None:
                if (
                    hasattr(env_cfg.rewards.too_deep_penalty, "params")
                    and "depth_threshold" in env_cfg.rewards.too_deep_penalty.params
                ):
                    env_cfg.rewards.too_deep_penalty.params["depth_threshold"] = wandb_config["depth_threshold"]

    # Update task-specific parameters
    if hasattr(env_cfg, "task"):
        if "target_position_noise" in wandb_config and wandb_config["target_position_noise"] is not None:
            if hasattr(env_cfg.task, "target_position_noise_std"):
                env_cfg.task.target_position_noise_std = wandb_config["target_position_noise"]

        if "terrain_difficulty" in wandb_config and wandb_config["terrain_difficulty"] is not None:
            if hasattr(env_cfg.task, "terrain_difficulty"):
                env_cfg.task.terrain_difficulty = wandb_config["terrain_difficulty"]

        if "rock_spawn_rate" in wandb_config and wandb_config["rock_spawn_rate"] is not None:
            if hasattr(env_cfg.task, "rock_spawn_rate"):
                env_cfg.task.rock_spawn_rate = wandb_config["rock_spawn_rate"]

        if "max_rocks" in wandb_config and wandb_config["max_rocks"] is not None:
            if hasattr(env_cfg.task, "max_rocks"):
                env_cfg.task.max_rocks = wandb_config["max_rocks"]

    # Update observation parameters
    if hasattr(env_cfg, "observations"):
        if "obs_noise_std" in wandb_config and wandb_config["obs_noise_std"] is not None:
            if hasattr(env_cfg.observations, "noise_std"):
                env_cfg.observations.noise_std = wandb_config["obs_noise_std"]

        if "proprioception_noise" in wandb_config and wandb_config["proprioception_noise"] is not None:
            if hasattr(env_cfg.observations, "proprioception_noise_std"):
                env_cfg.observations.proprioception_noise_std = wandb_config["proprioception_noise"]

    # Update action parameters
    if hasattr(env_cfg, "actions"):
        if "action_noise_std" in wandb_config and wandb_config["action_noise_std"] is not None:
            if hasattr(env_cfg.actions, "noise_std"):
                env_cfg.actions.noise_std = wandb_config["action_noise_std"]

        if "action_clip_range" in wandb_config and wandb_config["action_clip_range"] is not None:
            if hasattr(env_cfg.actions, "clip_range"):
                env_cfg.actions.clip_range = wandb_config["action_clip_range"]

    return env_cfg


def update_env_config_from_args(env_cfg, args_cli):
    """Update environment configuration with CLI arguments (takes precedence over wandb)."""
    # Update simulation parameters
    if hasattr(args_cli, "sim_dt") and args_cli.sim_dt is not None:
        env_cfg.sim.dt = args_cli.sim_dt
    if hasattr(args_cli, "decimation") and args_cli.decimation is not None:
        env_cfg.decimation = args_cli.decimation

    # Update environment parameters
    if hasattr(args_cli, "episode_length_s") and args_cli.episode_length_s is not None:
        env_cfg.episode_length_s = args_cli.episode_length_s
    if hasattr(args_cli, "num_envs_sweep") and args_cli.num_envs_sweep is not None:
        env_cfg.scene.num_envs = args_cli.num_envs_sweep

    # Update new reward weights
    if hasattr(env_cfg, "rewards"):
        for param_name, reward_name in _REWARD_MAPPINGS.items():
            if hasattr(args_cli, param_name) and getattr(args_cli, param_name) is not None:
                if hasattr(env_cfg.rewards, reward_name):
                    getattr(env_cfg.rewards, reward_name).weight = getattr(args_cli, param_name)

        # Update ExcavationReward parameters
        if hasattr(env_cfg.rewards, "excavation"):
            for param_name, param_key in _EXCAVATION_PARAM_MAPPINGS.items():
                if hasattr(args_cli, param_name) and getattr(args_cli, param_name) is not None:
                    if hasattr(env_cfg.rewards.excavation, "params") and param_key in env_cfg.rewards.excavation.params:
                        env_cfg.rewards.excavation.params[param_key] = getattr(args_cli, param_name)

        # Update other reward parameters
        if hasattr(env_cfg.rewards, "fast_movement_penalty"):
            if hasattr(args_cli, "velocity_threshold") and args_cli.velocity_threshold is not None:
                if (
                    hasattr(env_cfg.rewards.fast_movement_penalty, "params")
                    and "velocity_threshold" in env_cfg.rewards.fast_movement_penalty.params
                ):
                    env_cfg.rewards.fast_movement_penalty.params["velocity_threshold"] = args_cli.velocity_threshold
            if hasattr(args_cli, "penalty_scale") and args_cli.penalty_scale is not None:
                if (
                    hasattr(env_cfg.rewards.fast_movement_penalty, "params")
                    and "penalty_scale" in env_cfg.rewards.fast_movement_penalty.params
                ):
                    env_cfg.rewards.fast_movement_penalty.params["penalty_scale"] = args_cli.penalty_scale

        if hasattr(env_cfg.rewards, "too_deep_penalty"):
            if hasattr(args_cli, "depth_threshold") and args_cli.depth_threshold is not None:
                if (
                    hasattr(env_cfg.rewards.too_deep_penalty, "params")
                    and "depth_threshold" in env_cfg.rewards.too_deep_penalty.params
                ):
                    env_cfg.rewards.too_deep_penalty.params["depth_threshold"] = args_cli.depth_threshold

    # Update task-specific parameters
    if hasattr(env_cfg, "task"):
        if hasattr(args_cli, "target_position_noise") and args_cli.target_position_noise is not None:
            if hasattr(env_cfg.task, "target_position_noise_std"):
                env_cfg.task.target_position_noise_std = args_cli.target_position_noise

        if hasattr(args_cli, "terrain_difficulty") and args_cli.terrain_difficulty is not None:
            if hasattr(env_cfg.task, "terrain_difficulty"):
                env_cfg.task.terrain_difficulty = args_cli.terrain_difficulty

        if hasattr(args_cli, "rock_spawn_rate") and args_cli.rock_spawn_rate is not None:
            if hasattr(env_cfg.task, "rock_spawn_rate"):
                env_cfg.task.rock_spawn_rate = args_cli.rock_spawn_rate

        if hasattr(args_cli, "max_rocks") and args_cli.max_rocks is not None:
            if hasattr(env_cfg.task, "max_rocks"):
                env_cfg.task.max_rocks = args_cli.max_rocks

    # Update observation parameters
    if hasattr(env_cfg, "observations"):
        if hasattr(args_cli, "obs_noise_std") and args_cli.obs_noise_std is not None:
            if hasattr(env_cfg.observations, "noise_std"):
                env_cfg.observations.noise_std = args_cli.obs_noise_std

        if hasattr(args_cli, "proprioception_noise") and args_cli.proprioception_noise is not None:
            if hasattr(env_cfg.observations, "proprioception_noise_std"):
                env_cfg.observations.proprioception_noise_std = args_cli.proprioception_noise

    # Update action parameters
    if hasattr(env_cfg, "actions"):
        if hasattr(args_cli, "action_noise_std") and args_cli.action_noise_std is not None:
            if hasattr(env_cfg.actions, "noise_std"):
                env_cfg.actions.noise_std = args_cli.action_noise_std

        if hasattr(args_cli, "action_clip_range") and args_cli.action_clip_range is not None:
            if hasattr(env_cfg.actions, "clip_range"):
                env_cfg.actions.clip_range = args_cli.action_clip_range

    return env_cfg


parser = argparse.ArgumentParser(description="Train RL agent with SB3 and wandb sweep support for environment config.")
add_sb3_args(parser)
add_env_sweep_args(parser)

_, original_argv = get_task_and_clean_args()
args_cli = parser.parse_args(original_argv[1:])
task_name: str = args_cli.task
# Strip env sweep args from sys.argv so Hydra only sees its own key=value overrides
_, _remaining_argv = parser.parse_known_args(sys.argv[1:])
sys.argv[1:] = _remaining_argv
if args_cli.checkpoint:
    args_cli.checkpoint = to_absolute_path(args_cli.checkpoint)


@training_hydra_output(task_name)
@hydra_task_config(task_name, "sb3_ppo_cfg_entry_point")
def main(env_cfg, agent_cfg):
    """Train PPO agent with environment configuration sweep support."""
    mp.set_start_method("spawn", force=True)
    log_dir = setup_training_directory()
    tensorboard_dir = os.path.join(log_dir, "tensorboard") if args_cli.logger == "tensorboard" else None

    # Initialize wandb if available and not already initialized
    if WANDB_AVAILABLE:
        import wandb

        if wandb.run is None:
            # Only initialize if not running as part of a sweep
            run_id = os.getenv("WANDB_RUN_ID")
            if run_id is None and args_cli.logger == "wandb":
                # Initialize without config first, we'll update it later
                wandb.init(project="AgxCave-RewardSweep", dir=log_dir)

    # Update environment configuration from wandb sweep (first)
    env_cfg = update_env_config_from_wandb(env_cfg, args_cli)

    # Update environment configuration from CLI args (takes precedence)
    env_cfg = update_env_config_from_args(env_cfg, args_cli)

    if args_cli.headless:
        env_cfg.sim.headless = True

    num_envs = args_cli.num_envs if args_cli.num_envs is not None else agent_cfg["num_envs"]
    device = args_cli.device if args_cli.device != "cpu" else agent_cfg["device"]
    save_freq = (args_cli.save_freq if args_cli.save_freq is not None else agent_cfg.get("save_freq", 0)) * num_envs
    total_timesteps = (
        args_cli.total_timesteps
        if args_cli.total_timesteps is not None
        else agent_cfg.get(
            "total_timesteps", agent_cfg.get("max_iterations", 1000) * agent_cfg.get("n_steps", 2048) * num_envs
        )
    )

    print(f"Training {args_cli.task} for {total_timesteps:,} timesteps with {num_envs} envs")

    seed = args_cli.seed if args_cli.seed is not None else agent_cfg["seed"]
    env_fns = [create_sb3_env(i, args_cli.task, env_cfg, seed) for i in range(num_envs)]
    vec_env = Sb3VecEnvWrapper.create_vec_env(env_fns, agent_cfg, normalize_obs=args_cli.normalize)

    wandb_run = None
    if args_cli.logger == "wandb":
        # Create wandb config with both algorithm and environment parameters
        wandb_config = {
            "task": args_cli.task,
            "algorithm": "PPO",
            "num_envs": num_envs,
            "total_timesteps": total_timesteps,
            "learning_rate": agent_cfg["learning_rate"],
            "n_steps": agent_cfg["n_steps"],
            "device": device,
        }

        # Add environment configuration to wandb config
        if hasattr(env_cfg, "sim"):
            wandb_config["sim_dt"] = getattr(env_cfg.sim, "dt", None)
        wandb_config["decimation"] = getattr(env_cfg, "decimation", None)
        wandb_config["episode_length_s"] = getattr(env_cfg, "episode_length_s", None)

        # Add new reward weights to config if they exist
        if hasattr(env_cfg, "rewards"):
            reward_names = ["excavation", "fast_movement_penalty", "too_deep_penalty", "base_reward"]
            for reward_name in reward_names:
                if hasattr(env_cfg.rewards, reward_name):
                    reward_obj = getattr(env_cfg.rewards, reward_name)
                    wandb_config[f"{reward_name}_weight"] = getattr(reward_obj, "weight", None)

        task_clean = args_cli.task.lower().replace("-v0", "").replace("_", "-")
        wandb_run = setup_wandb_logging(
            project_name="AgxCave-RewardSweep",
            experiment_name=agent_cfg["experiment_name"],
            config=wandb_config,
            run_name=f"ppo_{task_clean}_env_sweep",
            tags=["sb3", "ppo", "env_sweep", task_clean],
            log_dir=log_dir,
        )

    if args_cli.checkpoint:
        model = PPO.load(args_cli.checkpoint, env=vec_env, device=device, tensorboard_log=tensorboard_dir)
    else:
        model = PPO(
            policy=agent_cfg["policy"],
            env=vec_env,
            learning_rate=agent_cfg["learning_rate"],
            n_steps=agent_cfg["n_steps"],
            batch_size=agent_cfg["batch_size"],
            n_epochs=agent_cfg["n_epochs"],
            gamma=agent_cfg["gamma"],
            gae_lambda=agent_cfg["gae_lambda"],
            clip_range=agent_cfg["clip_range"],
            ent_coef=agent_cfg["ent_coef"],
            vf_coef=agent_cfg["vf_coef"],
            max_grad_norm=agent_cfg["max_grad_norm"],
            verbose=1,
            tensorboard_log=tensorboard_dir,
            device=device,
        )

    callbacks = []

    if save_freq > 0:
        checkpoint_callback = (
            VecNormalizeCheckpointCallback(
                save_freq=save_freq, save_path=log_dir, name_prefix="model_checkpoint", verbose=1
            )
            if args_cli.normalize
            else CheckpointCallback(save_freq=save_freq, save_path=log_dir, name_prefix="model_checkpoint", verbose=1)
        )
        callbacks.append(checkpoint_callback)

    if args_cli.logger == "wandb" and wandb_run:
        wandb_callback = get_wandb_callback()
        if wandb_callback:
            callbacks.append(wandb_callback)

    print(f"Starting training - Logs: {log_dir}")

    model.learn(total_timesteps=total_timesteps, callback=callbacks, progress_bar=True)

    model.save(f"{log_dir}/final_model")
    if args_cli.normalize and isinstance(vec_env, VecNormalize):
        vec_env.save(f"{log_dir}/vec_normalize.pkl")

    print(f"Training completed! Model saved to: {log_dir}/final_model.zip")

    vec_env.close()
    if args_cli.logger == "wandb":
        try:
            import wandb

            wandb.finish()
        except Exception:
            pass


if __name__ == "__main__":
    main()
