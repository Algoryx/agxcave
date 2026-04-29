import argparse
import multiprocessing as mp
import os
import random
import sys

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxrl.sb3 import (
    create_sb3_env,
    get_wandb_callback,
    setup_logging_directory,
    setup_wandb_logging,
    Sb3VecEnvWrapper,
)
from agxcave.agxrl.sb3.callbacks import VideoEvalCallback, RewardBreakdownCallback
from .hydra_cli_utils import add_hydra_args, build_hydra_argv

import agxcave.agxtasks  # noqa: F401 - task registration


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
            print(f"Saved checkpoint: {model_path}.zip")
        return True


def _add_if_present(target: dict, source: dict, key: str):
    """Forward optional PPO kwargs only when explicitly present in config."""
    if key in source and source[key] is not None:
        target[key] = source[key]


def _resolve_policy_value(value):
    """Recursively resolve policy_kwargs values from config-friendly forms."""
    if isinstance(value, dict):
        return {k: _resolve_policy_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_policy_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_resolve_policy_value(v) for v in value)
    if isinstance(value, str):
        if value.startswith("torch.nn."):
            return eval(value, {"__builtins__": {}}, {"torch": torch})
        if value.startswith("nn."):
            return getattr(torch.nn, value.split(".", 1)[1])
    return value


def _parse_policy_kwargs(policy_kwargs):
    """Support both dict-style YAML and legacy string-style policy_kwargs."""
    if policy_kwargs is None:
        return None

    if isinstance(policy_kwargs, dict):
        return _resolve_policy_value(policy_kwargs)

    if isinstance(policy_kwargs, str):
        return eval(
            policy_kwargs,
            {"__builtins__": {}},
            {"torch": torch, "nn": torch.nn, "dict": dict},
        )

    raise TypeError(f"Unsupported policy_kwargs type: {type(policy_kwargs)}")


def configure_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    if parser is None:
        parser = argparse.ArgumentParser(description="Train an SB3 PPO agent on an AgxCave task.")

    parser.add_argument("--task", required=True, type=str, help="Name of the task to train.")
    parser.add_argument("--num_envs", type=int, default=None, help="Number of parallel environments.")
    parser.add_argument(
        "--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to run training on."
    )
    parser.add_argument("--headless", action="store_true", help="Run simulation in headless mode.")
    parser.add_argument(
        "--disable_graphics",
        action="store_true",
        help="Disable AGX graphics initialization for faster training when no cameras or rendering are needed.",
    )
    parser.add_argument(
        "--log_reward_terms",
        action="store_true",
        help="Log per-term episode reward breakdowns and curriculum values.",
    )
    parser.add_argument(
        "--logger",
        type=str,
        default="tensorboard",
        choices=["tensorboard", "wandb"],
        help="Logger to use for monitoring.",
    )
    parser.add_argument(
        "--normalize",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override VecNormalize usage. By default, follow the agent config.",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Restore weights from a checkpoint.")
    parser.add_argument("--total_timesteps", type=int, default=None, help="Total number of timesteps to train.")
    parser.add_argument("--save_freq", type=int, default=None, help="Save checkpoints every N steps.")
    parser.add_argument("--video_freq", type=int, default=None, help="Record evaluation videos every N steps.")
    parser.add_argument(
        "--video_episodes", type=int, default=1, help="Number of episodes per video evaluation batch."
    )
    parser.add_argument("--profile_envs", action="store_true", help="cProfile to profile all the environment processes")
    add_hydra_args(parser)
    parser.add_argument(
        "--wandb_project_name",
        default="AGXCave",
        help="The project name used with W&B logging. Defaults to AGXCave",
    )
    parser.add_argument(
        "agx_args",
        nargs=argparse.REMAINDER,
        help="Additional AGX arguments (use '--' to separate).",
    )

    return parser


def _run_sb3_training(env_cfg, agent_cfg, args_cli):
    mp.set_start_method("spawn", force=True)

    torch.manual_seed(agent_cfg["seed"])
    np.random.seed(agent_cfg["seed"])
    random.seed(agent_cfg["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if args_cli.headless:
        env_cfg.sim.headless = True

    if args_cli.disable_graphics:
        env_cfg.sim.enable_graphics = False
        env_cfg.sim.render_mode = None


    num_envs = args_cli.num_envs or agent_cfg["num_envs"]
    device = args_cli.device if args_cli.device != "cpu" else agent_cfg["device"]
    save_freq = (args_cli.save_freq or agent_cfg.get("save_freq", 0)) * num_envs
    total_timesteps = args_cli.total_timesteps or agent_cfg.get(
        "total_timesteps",
        agent_cfg.get("max_iterations", 1000) * agent_cfg.get("n_steps", 2048) * num_envs,
    )

    use_normalize = args_cli.normalize
    if use_normalize is None:
        use_normalize = agent_cfg.get("normalize_obs", False)


    print(f"Training {args_cli.task} for {total_timesteps:,} timesteps with {num_envs} envs")

    agx_args = list(args_cli.agx_args[1:]) if args_cli.agx_args else []
    env_fns = [
        create_sb3_env(
            i,
            args_cli.task,
            env_cfg,
            agent_cfg["seed"],
            profile=args_cli.profile_envs,
            agx_args=agx_args,
        )
        for i in range(num_envs)
    ]
    vec_env = Sb3VecEnvWrapper.create_vec_env(
        env_fns, agent_cfg, normalize_obs=use_normalize
    )

    log_dir = setup_logging_directory(agent_cfg["experiment_name"])

    wandb_run = None
    if args_cli.logger == "wandb":
        wandb_config = {
            "task": args_cli.task,
            "algorithm": "PPO",
            "num_envs": num_envs,
            "total_timesteps": total_timesteps,
            "device": device,
            "agent": agent_cfg,
            "env": env_cfg.to_dict(),
            "log_dir": log_dir,
        }
        task_clean = args_cli.task.lower().replace("-v0", "").replace("_", "-")
        wandb_run = setup_wandb_logging(
            project_name=args_cli.wandb_project_name,
            experiment_name=agent_cfg["experiment_name"],
            config=wandb_config,
            run_name=f"ppo_{task_clean}_sb3",
            tags=["sb3", "ppo", task_clean],
        )
        if wandb_run is not None:
            wandb_info_path = os.path.join(log_dir, "wandb_run.txt")
            with open(wandb_info_path, "w", encoding="utf-8") as handle:
                handle.write(f"id: {wandb_run.id}\n")
                handle.write(f"name: {wandb_run.name}\n")
                handle.write(f"url: {wandb_run.url}\n")

    if args_cli.checkpoint and use_normalize:
        checkpoint_dir = os.path.dirname(args_cli.checkpoint)

        vec_normalize_paths = [
            os.path.join(checkpoint_dir, "vec_normalize.pkl"),
            os.path.join(checkpoint_dir, "model_vecnormalize.pkl"),
        ]

        checkpoint_name = os.path.basename(args_cli.checkpoint)
        if "steps.zip" in checkpoint_name:
            timesteps = checkpoint_name.split("_steps.zip")[0].split("_")[-1]
            vec_normalize_paths.append(
                os.path.join(
                    checkpoint_dir,
                    f"vec_normalize_{timesteps}_steps.pkl",
                )
            )

        loaded = False
        for vec_path in vec_normalize_paths:
            if os.path.exists(vec_path):
                print(f"Loading VecNormalize from: {vec_path}")
                try:
                    vec_env = VecNormalize.load(vec_path, vec_env)
                    loaded = True
                    break
                except Exception as exc:
                    print(f"Failed to load {vec_path}: {exc}")

        if not loaded:
            print("Warning: No VecNormalize file found, using fresh normalization")

    if args_cli.checkpoint:
        model = PPO.load(args_cli.checkpoint, env=vec_env, device=device)
        model.set_env(vec_env)
    else:
        ppo_kwargs = dict(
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
            tensorboard_log=log_dir if args_cli.logger == "tensorboard" else None,
            device=device,
        )

        _add_if_present(ppo_kwargs, agent_cfg, "target_kl")
        _add_if_present(ppo_kwargs, agent_cfg, "clip_range_vf")
        _add_if_present(ppo_kwargs, agent_cfg, "use_sde")

        policy_kwargs = _parse_policy_kwargs(agent_cfg.get("policy_kwargs"))
        if policy_kwargs is not None:
            ppo_kwargs["policy_kwargs"] = policy_kwargs

        model = PPO(**ppo_kwargs)


    callbacks = []
    effective_save_freq = save_freq if save_freq > 0 else 500_000
    checkpoint_callback = SimpleCheckpointCallback(
        save_freq=effective_save_freq, save_path=log_dir, verbose=1
    )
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
        )
        callbacks.append(video_callback)
        print(
            f"Video evaluation enabled: every {eval_freq:,} steps, "
            f"{video_episodes} episode(s) per eval"
        )

    if args_cli.log_reward_terms:
        reward_callback = RewardBreakdownCallback(verbose=1)
        callbacks.append(reward_callback)
        print("Reward-term logging enabled.")
    
    if args_cli.logger == "wandb" and wandb_run:
        wandb_callback = get_wandb_callback()
        if wandb_callback:
            callbacks.append(wandb_callback)

    print(f"Starting training - Logs: {log_dir}")
    learn_kwargs = dict(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=True,
        reset_num_timesteps=False if args_cli.checkpoint else True,
    )

    if "log_interval" in agent_cfg and agent_cfg["log_interval"] is not None:
        learn_kwargs["log_interval"] = agent_cfg["log_interval"]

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
        raise ValueError("You must provide --task to train a PPO agent.")

    original_argv = sys.argv.copy()
    sys.argv = [sys.argv[0]] + build_hydra_argv(args_namespace)
    try:
        @hydra_task_config(args_namespace.task, "sb3_cfg_entry_point")
        def _train(env_cfg, agent_cfg, cli_args):
            _run_sb3_training(env_cfg, agent_cfg, cli_args)

        _train(args_namespace)
    finally:
        sys.argv = original_argv
    print("exitinga")


if __name__ == "__main__":
    parser = configure_parser()
    args = parser.parse_args()
    main(args_namespace=args)
