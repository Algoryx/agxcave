# Karam Daaboul | daaboul@fzi.de

import argparse
import multiprocessing as mp
import os
import sys
from hydra.utils import to_absolute_path
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxrl.sb3 import (
    get_task_and_clean_args,
    create_sb3_env,
    setup_training_directory,
    training_hydra_args,
    Sb3VecEnvWrapper,
    setup_wandb_logging,
    get_wandb_callback,
)
from agxcave.agxrl.sb3.callbacks import VideoEvalCallback
import agxcave.agxtasks  # noqa: F401 - task registration

import torch
import numpy as np
import random


def add_sb3_args(parser):
    parser.add_argument("--task", type=str, required=True, help="Name of the task.")
    parser.add_argument("--num-envs", type=int, default=None, help="Number of environments.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device for training")
    parser.add_argument("--headless", action="store_true", help="Run simulation in headless mode")
    parser.add_argument(
        "--logger", type=str, default="tensorboard", choices=["tensorboard", "wandb"], help="Logger to use"
    )
    parser.add_argument("--normalize", action="store_true", default=False, help="Use VecNormalize wrapper")
    parser.add_argument("--checkpoint", type=str, default=None, help="Continue training from checkpoint.")
    parser.add_argument("--total-timesteps", type=int, default=None, help="Total timesteps to train")
    parser.add_argument("--save-freq", type=int, default=None, help="Save checkpoint every N steps")
    parser.add_argument("--video-freq", type=int, default=None, help="Record evaluation video every N steps")
    parser.add_argument("--video-episodes", type=int, default=1, help="Number of episodes per video evaluation")


parser = argparse.ArgumentParser(description="Train RL agent with SB3.")
add_sb3_args(parser)


class SimpleCheckpointCallback(BaseCallback):
    def __init__(self, save_freq: int, save_path: str, verbose: int = 1):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.last_save = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_save >= self.save_freq:
            model_path = f"{self.save_path}/model_checkpoint_{self.num_timesteps}_steps"
            self.model.save(model_path)
            self.last_save = self.num_timesteps
            print(f"✅ SAVED CHECKPOINT: {model_path}.zip")
        return True


_, original_argv = get_task_and_clean_args()
args_cli = parser.parse_args(original_argv[1:])
task_name: str = args_cli.task
if args_cli.checkpoint:
    args_cli.checkpoint = to_absolute_path(args_cli.checkpoint)
sys.argv[1:] = training_hydra_args(sys.argv[1:])


@hydra_task_config(task_name, "sb3_cfg_entry_point")
def main(env_cfg, agent_cfg):
    mp.set_start_method("spawn", force=True)
    log_dir = setup_training_directory()
    tensorboard_dir = os.path.join(log_dir, "tensorboard") if args_cli.logger == "tensorboard" else None

    # Set global seeds
    torch.manual_seed(agent_cfg["seed"])
    np.random.seed(agent_cfg["seed"])
    random.seed(agent_cfg["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if args_cli.headless:
        env_cfg.sim.headless = True

    num_envs = args_cli.num_envs or agent_cfg["num_envs"]
    device = args_cli.device if args_cli.device != "cpu" else agent_cfg["device"]
    save_freq = (args_cli.save_freq or agent_cfg.get("save_freq", 0)) * num_envs
    total_timesteps = args_cli.total_timesteps or agent_cfg.get(
        "total_timesteps", agent_cfg.get("max_iterations", 1000) * agent_cfg.get("n_steps", 2048) * num_envs
    )

    print(f"Training {args_cli.task} for {total_timesteps:,} timesteps with {num_envs} envs")

    env_fns = [create_sb3_env(i, args_cli.task, env_cfg, agent_cfg["seed"], True) for i in range(num_envs)]
    vec_env = Sb3VecEnvWrapper.create_vec_env(env_fns, agent_cfg, normalize_obs=args_cli.normalize)

    wandb_run = None
    if args_cli.logger == "wandb":
        # Include full agent and environment configurations
        wandb_config = {
            "task": args_cli.task,
            "algorithm": "PPO",
            "num_envs": num_envs,
            "total_timesteps": total_timesteps,
            "device": device,
            # Add all agent configuration (agent_cfg is already a dict)
            "agent": agent_cfg,
            # Add all environment configuration (env_cfg has to_dict method)
            "env": env_cfg.to_dict(),
        }
        task_clean = args_cli.task.lower().replace("-v0", "").replace("_", "-")
        wandb_run = setup_wandb_logging(
            project_name="AgxCave",
            experiment_name=agent_cfg["experiment_name"],
            config=wandb_config,
            run_name=f"ppo_{task_clean}_sb3",
            tags=["sb3", "ppo", task_clean],
            log_dir=log_dir,
        )

    # Handle VecNormalize loading when resuming from checkpoint
    if args_cli.checkpoint and args_cli.normalize:
        checkpoint_dir = os.path.dirname(args_cli.checkpoint)

        # Try to find VecNormalize file (multiple naming patterns)
        vec_normalize_paths = [
            os.path.join(checkpoint_dir, "vec_normalize.pkl"),
            os.path.join(checkpoint_dir, "model_vecnormalize.pkl"),
        ]

        # Also try timestep-based naming
        checkpoint_name = os.path.basename(args_cli.checkpoint)
        if "steps.zip" in checkpoint_name:
            timesteps = checkpoint_name.split("_steps.zip")[0].split("_")[-1]
            vec_normalize_paths.append(os.path.join(checkpoint_dir, f"vec_normalize_{timesteps}_steps.pkl"))

        # Load the first VecNormalize file found
        loaded = False
        for vec_path in vec_normalize_paths:
            if os.path.exists(vec_path):
                print(f"Loading VecNormalize from: {vec_path}")
                try:
                    vec_env = VecNormalize.load(vec_path, vec_env)
                    loaded = True
                    break
                except Exception as e:
                    print(f"Failed to load {vec_path}: {e}")

        if not loaded:
            print("Warning: No VecNormalize file found, using fresh normalization")

    if args_cli.checkpoint:
        model = PPO.load(args_cli.checkpoint, env=vec_env, device=device, tensorboard_log=tensorboard_dir)
        # Ensure the model uses the correctly loaded VecNormalize environment
        model.set_env(vec_env)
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

    # Always save checkpoints during training (use default if not specified)
    effective_save_freq = save_freq if save_freq > 0 else 500_000  # Default every 500k steps

    checkpoint_callback = SimpleCheckpointCallback(save_freq=effective_save_freq, save_path=log_dir, verbose=1)
    callbacks.append(checkpoint_callback)
    print(f"📊 Checkpoint callback added: save every {effective_save_freq:,} steps")

    # Add video evaluation callback if eval_freq is configured
    eval_freq = args_cli.video_freq or agent_cfg.get("eval_freq", 0)
    if eval_freq > 0:
        video_eval_freq = eval_freq * num_envs  # Convert to steps
        video_episodes = args_cli.video_episodes or agent_cfg.get("n_eval_episodes", 1)

        video_callback = VideoEvalCallback(
            task_name=args_cli.task,
            env_cfg=env_cfg,
            eval_freq=video_eval_freq,
            save_path=log_dir,
            n_eval_episodes=video_episodes,
            deterministic=True,
            verbose=1,
            force_headless=args_cli.headless,  # Pass headless flag from CLI
        )
        callbacks.append(video_callback)
        print(f"Video evaluation enabled: every {eval_freq:,} steps, {video_episodes} episodes per eval")

    if args_cli.logger == "wandb" and wandb_run:
        wandb_callback = get_wandb_callback()
        if wandb_callback:
            callbacks.append(wandb_callback)

    print(f"Starting training - Logs: {log_dir}")

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=True,
        reset_num_timesteps=False if args_cli.checkpoint else True,
    )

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
