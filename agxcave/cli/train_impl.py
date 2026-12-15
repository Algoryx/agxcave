import argparse
import multiprocessing as mp
import os
import random
import sys
from enum import Enum
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import yaml
from hydra.utils import to_absolute_path
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.preprocessing import is_image_space
from stable_baselines3.common.vec_env import VecNormalize

import agxcave.agxtasks  # noqa: F401 - task registration
from agxcave.agxenvs.utils.dict import replace_slices_with_strings
from agxcave.agxenvs.utils.hydra_utils import convert_numpy_types_minimal, hydra_task_config
from agxcave.agxrl.sb3 import (
    Sb3VecEnvWrapper,
    create_sb3_env,
    expected_vec_normalize_path,
    get_wandb_callback,
    normalize_obs_enabled,
    setup_training_directory,
    setup_wandb_logging,
    training_hydra_output,
)
from agxcave.agxrl.sb3.callbacks import RewardBreakdownCallback, VideoEvalCallback
from agxcave.agxrl.sb3.wrappers import resolve_obs_groups
from agxcave.config_path_utils import serialize_config_path

from .hydra_cli_utils import build_hydra_argv

# Force wandb to use thread-isolated service layers to survive spawn processes
os.environ["WANDB_START_METHOD"] = "thread"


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
            print(f"Saved checkpoint: {model_path}.zip")
        return True


def _add_optional_cfg(target: dict, source: dict, key: str):
    """Forward optional PPO/SAC kwargs only when explicitly present in config."""
    if key in source and source[key] is not None:
        target[key] = source[key]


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


def _parse_policy_kwargs(policy_kwargs):
    """Parse YAML mapping policy_kwargs into SB3-compatible values."""
    if policy_kwargs is None:
        raise ValueError("policy_kwargs cannot be null. Omit the key or configure it as a YAML mapping.")

    if isinstance(policy_kwargs, dict):
        return _resolve_policy_value(policy_kwargs)

    if isinstance(policy_kwargs, str):
        raise TypeError(
            "String policy_kwargs are no longer supported. Configure policy_kwargs as a YAML mapping, "
            "for example: policy_kwargs: {activation_fn: nn.ELU, net_arch: [512, 256, 128]}"
        )

    raise TypeError(f"policy_kwargs must be a YAML mapping, got {type(policy_kwargs)}")


def _create_ppo_model(vec_env, agent_cfg, device, tensorboard_dir):
    """Create a PPO model with the given configuration."""
    ppo_kwargs: dict[str, Any] = {
        "policy": agent_cfg["policy"],
        "env": vec_env,
        "learning_rate": agent_cfg["learning_rate"],
        "n_steps": agent_cfg["n_steps"],
        "batch_size": agent_cfg["batch_size"],
        "n_epochs": agent_cfg["n_epochs"],
        "gamma": agent_cfg["gamma"],
        "gae_lambda": agent_cfg["gae_lambda"],
        "clip_range": agent_cfg["clip_range"],
        "ent_coef": agent_cfg["ent_coef"],
        "vf_coef": agent_cfg["vf_coef"],
        "max_grad_norm": agent_cfg["max_grad_norm"],
        "seed": agent_cfg["seed"],
        "verbose": 1,
        "tensorboard_log": tensorboard_dir,
        "device": device,
    }

    # Add optional settings defined in sb3_ppo_cfg.yaml
    _add_optional_cfg(ppo_kwargs, agent_cfg, "target_kl")
    _add_optional_cfg(ppo_kwargs, agent_cfg, "clip_range_vf")
    _add_optional_cfg(ppo_kwargs, agent_cfg, "use_sde")

    # Add optional PPO arguments
    if "policy_kwargs" in agent_cfg:
        ppo_kwargs["policy_kwargs"] = _parse_policy_kwargs(agent_cfg["policy_kwargs"])

    _configure_observation_policy(ppo_kwargs, vec_env)
    return PPO(**ppo_kwargs)


def _create_sac_model(vec_env, agent_cfg, device, tensorboard_dir):
    """Create a SAC model with the given configuration."""
    sac_kwargs: dict[str, Any] = {
        "policy": agent_cfg["policy"],
        "env": vec_env,
        "learning_rate": agent_cfg["learning_rate"],
        "buffer_size": agent_cfg.get("buffer_size", 1000000),
        "learning_starts": agent_cfg.get("learning_starts", 10000),
        "batch_size": agent_cfg["batch_size"],
        "tau": agent_cfg.get("tau", 0.005),
        "gamma": agent_cfg["gamma"],
        "train_freq": agent_cfg.get("train_freq", 1),
        "gradient_steps": agent_cfg.get("gradient_steps", 1),
        "ent_coef": agent_cfg.get("ent_coef", "auto"),
        "target_entropy": agent_cfg.get("target_entropy", "auto"),
        "seed": agent_cfg["seed"],
        "verbose": 1,
        "tensorboard_log": tensorboard_dir,
        "device": device,
    }

    # Add optional SAC settings
    _add_optional_cfg(sac_kwargs, agent_cfg, "use_sde")
    _add_optional_cfg(sac_kwargs, agent_cfg, "sde_sample_freq")

    # Add optional SAC arguments
    if "policy_kwargs" in agent_cfg:
        sac_kwargs["policy_kwargs"] = _parse_policy_kwargs(agent_cfg["policy_kwargs"])

    _configure_observation_policy(sac_kwargs, vec_env)
    return SAC(**sac_kwargs)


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


def _yaml_safe_data(data):
    if isinstance(data, Path):
        return serialize_config_path(data)
    if isinstance(data, dict):
        return {str(key): _yaml_safe_data(value) for key, value in data.items()}
    if isinstance(data, (list, tuple, set)):
        return [_yaml_safe_data(value) for value in data]
    if isinstance(data, np.ndarray):
        return _yaml_safe_data(data.tolist())
    if isinstance(data, np.generic):
        return _yaml_safe_data(data.item())
    if isinstance(data, Enum):
        return data.name
    if isinstance(data, type):
        return f"{data.__module__}.{data.__qualname__}"
    if data is None or isinstance(data, (str, int, float, bool)):
        return data
    if hasattr(data, "to_dict"):
        return _yaml_safe_data(data.to_dict())
    return str(data)


def _cfg_to_yaml_data(cfg):
    data = cfg if isinstance(cfg, dict) else cfg.to_dict()
    data = replace_slices_with_strings(data)
    data = convert_numpy_types_minimal(data)
    return _yaml_safe_data(data)


def _save_yaml(path: str, data):
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def _save_resolved_configs(log_dir: str, env_cfg, agent_cfg: dict):
    _save_yaml(os.path.join(log_dir, "agent.yaml"), _cfg_to_yaml_data(agent_cfg))
    _save_yaml(os.path.join(log_dir, "env.yaml"), _cfg_to_yaml_data(env_cfg))


def _run_sb3_training(env_cfg, agent_cfg, args_cli):
    mp.set_start_method("spawn", force=True)

    algorithm = getattr(args_cli, "algorithm", "PPO")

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

    torch.manual_seed(agent_cfg["seed"])
    np.random.seed(agent_cfg["seed"])
    random.seed(agent_cfg["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if args_cli.headless:
        env_cfg.sim.headless = True
    env_cfg.sim.render_interval = args_cli.render_interval

    num_envs = (
        args_cli.num_envs if args_cli.num_envs is not None else agent_cfg.get("num_envs", agent_cfg.get("num-envs"))
    )
    if not isinstance(num_envs, int) or num_envs < 1:
        raise ValueError(
            f"Invalid number of parallel environments: {num_envs!r}. "
            "Set a positive integer using --num-envs or agent.num_envs in the config file."
        )
    device = args_cli.device or agent_cfg["device"]
    save_freq = (args_cli.save_freq or agent_cfg.get("save_freq", 0)) * num_envs

    # Calculate total_timesteps based on algorithm
    if args_cli.total_timesteps:
        total_timesteps = args_cli.total_timesteps
    elif "total_timesteps" in agent_cfg:
        total_timesteps = agent_cfg["total_timesteps"]
    else:
        # For PPO: max_iterations * n_steps * num_envs
        # For SAC: max_iterations * num_envs (SAC doesn't use n_steps)
        max_iterations = agent_cfg.get("max_iterations", 1000)
        if algorithm == "PPO":
            n_steps = agent_cfg.get("n_steps", 2048)
            total_timesteps = max_iterations * n_steps * num_envs
        else:  # SAC
            total_timesteps = max_iterations * num_envs

    use_normalize = normalize_obs_enabled(agent_cfg)
    run_agent_cfg = dict(agent_cfg)
    run_agent_cfg.update(
        {
            "num_envs": num_envs,
            "device": device,
            "total_timesteps": total_timesteps,
            "algorithm": algorithm,
        }
    )

    print(f"Training {args_cli.task} with {algorithm} for {total_timesteps:,} timesteps with {num_envs} envs")
    print(f"agent.normalize_obs: {use_normalize}")

    log_dir = setup_training_directory()
    tensorboard_dir = os.path.join(log_dir, "tensorboard") if args_cli.logger == "tensorboard" else None
    _save_resolved_configs(log_dir, env_cfg, run_agent_cfg)

    agx_args = list(args_cli.agx_args) if getattr(args_cli, "agx_args", None) else []
    env_fns = [
        create_sb3_env(
            i,
            args_cli.task,
            env_cfg,
            agent_cfg["seed"],
            profile=args_cli.profile_envs,
            agx_args=agx_args,
            obs_groups=agent_cfg["obs_groups"],
            policy=agent_cfg.get("policy"),
        )
        for i in range(num_envs)
    ]
    resuming_normalized_checkpoint = bool(args_cli.checkpoint and use_normalize)
    if resuming_normalized_checkpoint:
        # First create the vector environment without normalization. Then load
        # the checkpoint's VecNormalize state onto that raw environment. The
        # saved statistics expect raw observations; wrapping first would
        # normalize observations twice.
        vec_env = Sb3VecEnvWrapper.create_vec_env(env_fns, agent_cfg, normalize_obs=False)
        vec_normalize_path = expected_vec_normalize_path(args_cli.checkpoint)
        if not os.path.isfile(vec_normalize_path):
            raise FileNotFoundError(
                f"agent.normalize_obs is true, but the expected VecNormalize file was not found: {vec_normalize_path}"
            )
        print(f"Loading VecNormalize from: {vec_normalize_path}")
        vec_env = VecNormalize.load(vec_normalize_path, vec_env)
    else:
        vec_env = Sb3VecEnvWrapper.create_vec_env(env_fns, agent_cfg, normalize_obs=use_normalize)

    wandb_run = None
    if args_cli.logger == "wandb":
        wandb_config = {
            "task": args_cli.task,
            "algorithm": algorithm,
            "num_envs": num_envs,
            "total_timesteps": total_timesteps,
            "device": device,
            "agent": run_agent_cfg,
            "env": env_cfg.to_dict(),
            "log_dir": log_dir,
        }
        task_clean = args_cli.task.lower().replace("-v0", "").replace("_", "-")
        wandb_run = setup_wandb_logging(
            project_name=args_cli.wandb_project_name,
            experiment_name=agent_cfg["experiment_name"],
            config=wandb_config,
            run_name=f"{algorithm.lower()}_{task_clean}_sb3",
            tags=["sb3", algorithm.lower(), task_clean],
        )
        if wandb_run is not None:
            wandb_info_path = os.path.join(log_dir, "wandb_run.txt")
            with open(wandb_info_path, "w", encoding="utf-8") as handle:
                handle.write(f"id: {wandb_run.id}\n")
                handle.write(f"name: {wandb_run.name}\n")
                handle.write(f"url: {wandb_run.url}\n")

    if args_cli.checkpoint:
        if algorithm == "PPO":
            model_class = PPO
        elif algorithm == "SAC":
            model_class = SAC
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")
        model = model_class.load(
            args_cli.checkpoint,
            env=vec_env,
            device=device,
            tensorboard_log=tensorboard_dir,
            seed=agent_cfg["seed"],
        )
        model.set_env(vec_env)
    else:
        # Create the appropriate model based on algorithm
        if algorithm == "PPO":
            model = _create_ppo_model(vec_env, agent_cfg, device, tensorboard_dir)
        elif algorithm == "SAC":
            model = _create_sac_model(vec_env, agent_cfg, device, tensorboard_dir)
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")

    callbacks = []
    effective_save_freq = save_freq if save_freq > 0 else 500_000
    checkpoint_callback = SimpleCheckpointCallback(save_freq=effective_save_freq, save_path=log_dir, verbose=1)
    callbacks.append(checkpoint_callback)
    if effective_save_freq:
        print(f"Checkpoint callback added: saving every {effective_save_freq:,} steps")

    eval_freq = args_cli.video_freq or agent_cfg.get("eval_freq", 0)
    if eval_freq > 0:
        video_eval_freq = eval_freq * num_envs
        video_episodes = args_cli.video_episodes or agent_cfg.get("n_eval_episodes", 1)

        video_callback = VideoEvalCallback(
            task_name=args_cli.task,
            env_cfg=env_cfg,
            eval_freq=video_eval_freq,
            save_path=log_dir,
            n_eval_episodes=video_episodes,
            deterministic=True,
            verbose=1,
            force_headless=args_cli.headless,
            obs_groups=agent_cfg["obs_groups"],
            policy=agent_cfg.get("policy"),
        )
        callbacks.append(video_callback)
        print(f"Video evaluation enabled: every {eval_freq:,} steps, {video_episodes} episode(s) per eval")

    reward_callback = RewardBreakdownCallback(verbose=1)
    callbacks.append(reward_callback)

    if args_cli.logger == "wandb" and wandb_run:
        wandb_callback = get_wandb_callback()
        if wandb_callback:
            callbacks.append(wandb_callback)

    print(f"Starting training - Logs: {log_dir}")
    learn_kwargs: dict[str, Any] = {
        "total_timesteps": total_timesteps,
        "callback": callbacks,
        "progress_bar": True,
        "reset_num_timesteps": False if args_cli.checkpoint else True,
    }

    if "log_interval" in agent_cfg and agent_cfg["log_interval"] is not None:
        learn_kwargs["log_interval"] = agent_cfg["log_interval"]

    # Queue this run's worker seeds after any checkpoint has been loaded.
    vec_env.seed(agent_cfg["seed"])
    model.learn(**learn_kwargs)

    model.save(f"{log_dir}/final_model")
    if use_normalize and isinstance(vec_env, VecNormalize):
        vec_env.save(f"{log_dir}/vec_normalize.pkl")

    print(f"Training completed! Model saved to: {log_dir}/final_model.zip")

    vec_env.close()
    print("Closed")
    if args_cli.logger == "wandb":
        try:
            import wandb

            wandb.finish()
        except ImportError:
            pass


def main(args_namespace: argparse.Namespace):
    if not getattr(args_namespace, "task", None):
        raise ValueError("You must provide a task to train an SB3 agent.")

    # Determine the agent config entry point based on algorithm
    algorithm = getattr(args_namespace, "algorithm", "PPO")
    agent_cfg_entry_point = f"sb3_{algorithm.lower()}_cfg_entry_point"

    original_argv = sys.argv.copy()
    # Resolve source paths before Hydra can change the working directory.
    if args_namespace.checkpoint:
        args_namespace.checkpoint = to_absolute_path(args_namespace.checkpoint)
    sys.argv = [sys.argv[0]] + build_hydra_argv(args_namespace)
    try:

        @hydra_task_config(args_namespace.task, agent_cfg_entry_point)
        def _train(env_cfg, agent_cfg, cli_args):
            _run_sb3_training(env_cfg, agent_cfg, cli_args)

        with training_hydra_output(args_namespace.task):
            _train(args_namespace)
    finally:
        sys.argv = original_argv
    print("Exiting")
