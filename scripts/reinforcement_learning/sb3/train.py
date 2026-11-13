# Karam Daaboul | daaboul@fzi.de

import argparse
import multiprocessing as mp
import os
import random

import gymnasium as gym
import numpy as np
import torch
import yaml
from hydra.utils import to_absolute_path
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.preprocessing import is_image_space
from stable_baselines3.common.vec_env import VecNormalize

import agxcave.agxtasks  # noqa: F401 - task registration
from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxrl.sb3 import (
    Sb3VecEnvWrapper,
    create_sb3_env,
    expected_vec_normalize_path,
    get_task_and_clean_args,
    get_wandb_callback,
    normalize_obs_enabled,
    setup_training_directory,
    setup_wandb_logging,
    training_hydra_output,
)
from agxcave.agxrl.sb3.callbacks import VideoEvalCallback
from agxcave.agxrl.sb3.wrappers import resolve_obs_groups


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
            vec_normalize = self.model.get_vec_normalize_env()
            if vec_normalize is not None:
                vec_normalize_path = f"{self.save_path}/vec_normalize_{self.num_timesteps}_steps.pkl"
                vec_normalize.save(vec_normalize_path)
                print(f"Saved VecNormalize stats: {vec_normalize_path}")
            self.last_save = self.num_timesteps
            print(f"✅ SAVED CHECKPOINT: {model_path}.zip")
        return True


def _configure_single_observation_policy(kwargs, space):
    policy = kwargs["policy"]
    if policy == "MultiInputPolicy":
        raise ValueError("MultiInputPolicy requires a dictionary policy observation space.")
    if policy == "CnnPolicy":
        if not is_image_space(space, check_channels=True, normalized_image=True):
            raise ValueError("CnnPolicy requires a compatible image Box observation.")
        _validate_image_space("policy", space)
        if space.dtype != np.uint8:
            policy_kwargs = kwargs.setdefault("policy_kwargs", {})
            policy_kwargs.setdefault("normalize_images", False)
            if policy_kwargs["normalize_images"]:
                raise ValueError("Float image observations require 'policy_kwargs.normalize_images: false'.")
    elif policy == "MlpPolicy" and (not isinstance(space, gym.spaces.Box) or len(space.shape) != 1):
        raise ValueError("MlpPolicy requires a vector Box observation.")


def _configure_observation_policy(kwargs, vec_env):
    space = vec_env.observation_space
    policy = kwargs["policy"]

    if not isinstance(space, gym.spaces.Dict):
        _configure_single_observation_policy(kwargs, space)
        return
    if policy != "MultiInputPolicy":
        raise ValueError("A dictionary policy observation space requires MultiInputPolicy.")

    images = {
        key: subspace
        for key, subspace in space.spaces.items()
        if is_image_space(subspace, check_channels=True, normalized_image=True)
    }
    for key, image in images.items():
        _validate_image_space(key, image)

    has_float = any(image.dtype != np.uint8 for image in images.values())
    if not has_float:
        return
    if any(image.dtype == np.uint8 for image in images.values()):
        raise ValueError(
            "SB3 observation dictionaries containing both uint8 and float images are not currently supported."
        )
    policy_kwargs = kwargs.setdefault("policy_kwargs", {})
    policy_kwargs.setdefault("normalize_images", False)
    if policy_kwargs["normalize_images"]:
        raise ValueError(
            "Float image observations require 'policy_kwargs.normalize_images: false' with the default image extractor."
        )


def _validate_image_space(key, image):
    is_raw = image.dtype == np.uint8 and np.all(image.low == 0) and np.all(image.high == 255)
    is_normalized = (
        np.issubdtype(image.dtype, np.floating)
        and np.all(image.high == 1)
        and (np.all(image.low == 0) or np.all(image.low == -1))
    )
    if not (is_raw or is_normalized):
        raise ValueError(f"Image observation {key!r} needs float bounds [0, 1] or [-1, 1], or uint8 bounds [0, 255].")
    channels_first = image.shape[0] in (1, 3, 4)
    height, width = image.shape[1:] if channels_first else image.shape[:2]
    if min(height, width) < 36:
        raise ValueError(f"Image observation {key!r} must be at least 36 pixels in each dimension for SB3 CNN.")
    if is_normalized and not channels_first:
        raise ValueError("Normalized image observations must use channel-first layout.")


def _resolve_policy_value(value):
    """Recursively resolve policy_kwargs values from config-friendly forms."""
    match value:
        case dict():
            return {k: _resolve_policy_value(v) for k, v in value.items()}
        case list():
            return [_resolve_policy_value(v) for v in value]
        case tuple():
            return tuple(_resolve_policy_value(v) for v in value)
        case str():
            torch_nn_name = None
            # Right now we only support torch.nn functions in the sb3_ppo_cfg.yaml
            if value.startswith("torch.nn."):
                torch_nn_name = value.removeprefix("torch.nn.")
            if value.startswith("nn."):
                torch_nn_name = value.removeprefix("nn.")
            if torch_nn_name is not None:
                if not hasattr(torch.nn, torch_nn_name):
                    raise ValueError(f"Unknown torch.nn symbol in policy_kwargs: {value}")
                return getattr(torch.nn, torch_nn_name)
    return value


_, original_argv = get_task_and_clean_args()
args_cli = parser.parse_args(original_argv[1:])
task_name: str = args_cli.task
if args_cli.checkpoint:
    args_cli.checkpoint = to_absolute_path(args_cli.checkpoint)


@training_hydra_output(task_name)
@hydra_task_config(task_name, "sb3_ppo_cfg_entry_point")
def main(env_cfg, agent_cfg):
    mp.set_start_method("spawn", force=True)
    log_dir = setup_training_directory()
    tensorboard_dir = os.path.join(log_dir, "tensorboard") if args_cli.logger == "tensorboard" else None

    agent_cfg = dict(agent_cfg)
    if args_cli.checkpoint:
        saved_agent_path = os.path.join(os.path.dirname(os.path.abspath(args_cli.checkpoint)), "agent.yaml")
        if os.path.isfile(saved_agent_path):
            with open(saved_agent_path, encoding="utf-8") as stream:
                saved_agent = yaml.safe_load(stream) or {}
            agent_cfg["obs_groups"] = saved_agent.get("obs_groups")
            if "policy" in saved_agent:
                agent_cfg["policy"] = saved_agent["policy"]
    agent_cfg["obs_groups"] = resolve_obs_groups(agent_cfg.get("obs_groups"))

    # Set global seeds
    torch.manual_seed(agent_cfg["seed"])
    np.random.seed(agent_cfg["seed"])
    random.seed(agent_cfg["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if args_cli.headless:
        env_cfg.sim.headless = True

    num_envs = (
        args_cli.num_envs if args_cli.num_envs is not None else agent_cfg.get("num_envs", agent_cfg.get("num-envs"))
    )
    if not isinstance(num_envs, int) or num_envs < 1:
        raise ValueError(
            f"Invalid number of parallel environments: {num_envs!r}. "
            "Set a positive integer using --num-envs or agent.num_envs in the config file."
        )
    device = args_cli.device if args_cli.device != "cpu" else agent_cfg["device"]
    save_freq = (args_cli.save_freq or agent_cfg.get("save_freq", 0)) * num_envs
    total_timesteps = args_cli.total_timesteps or agent_cfg.get(
        "total_timesteps", agent_cfg.get("max_iterations", 1000) * agent_cfg.get("n_steps", 2048) * num_envs
    )

    print(f"Training {args_cli.task} for {total_timesteps:,} timesteps with {num_envs} envs")

    env_fns = [
        create_sb3_env(
            i,
            args_cli.task,
            env_cfg,
            agent_cfg["seed"],
            True,
            obs_groups=agent_cfg["obs_groups"],
            policy=agent_cfg.get("policy"),
        )
        for i in range(num_envs)
    ]
    use_normalize = normalize_obs_enabled(agent_cfg) or args_cli.normalize
    resuming_normalized_checkpoint = bool(args_cli.checkpoint and use_normalize)
    if resuming_normalized_checkpoint:
        vec_env = Sb3VecEnvWrapper.create_vec_env(env_fns, agent_cfg, normalize_obs=False)
        vec_normalize_path = expected_vec_normalize_path(args_cli.checkpoint)
        if not os.path.isfile(vec_normalize_path):
            raise FileNotFoundError(
                f"Observation normalization is enabled, but the expected VecNormalize file was not found: "
                f"{vec_normalize_path}"
            )
        print(f"Loading VecNormalize from: {vec_normalize_path}")
        vec_env = VecNormalize.load(vec_normalize_path, vec_env)
    else:
        vec_env = Sb3VecEnvWrapper.create_vec_env(env_fns, agent_cfg, normalize_obs=use_normalize)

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

    if args_cli.checkpoint:
        model = PPO.load(args_cli.checkpoint, env=vec_env, device=device, tensorboard_log=tensorboard_dir)
        # Ensure the model uses the correctly loaded VecNormalize environment
        model.set_env(vec_env)
    else:
        policy_kwargs = _resolve_policy_value(agent_cfg.get("policy_kwargs") or {})
        if not isinstance(policy_kwargs, dict):
            raise TypeError("policy_kwargs must be a YAML mapping.")
        model_kwargs = {"policy": agent_cfg["policy"], "policy_kwargs": policy_kwargs}
        _configure_observation_policy(model_kwargs, vec_env)
        policy_kwargs = model_kwargs["policy_kwargs"]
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
            **({"policy_kwargs": policy_kwargs} if policy_kwargs else {}),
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
            obs_groups=agent_cfg["obs_groups"],
            policy=agent_cfg.get("policy"),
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
    if use_normalize and isinstance(vec_env, VecNormalize):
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
