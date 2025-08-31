# Karam Daaboul | daaboul@fzi.de

import argparse
import multiprocessing as mp
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import VecNormalize

from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxrl.sb3 import (
    get_task_and_clean_args, 
    create_sb3_env,
    setup_logging_directory,
    Sb3VecEnvWrapper,
    setup_wandb_logging,
    get_wandb_callback,
    VecNormalizeCheckpointCallback
)
import agxcave.agxtasks  # noqa: F401 - task registration


def add_sb3_args(parser):
    parser.add_argument("--task", type=str, default=None, help="Name of the task.")
    parser.add_argument("--num_envs", type=int, default=None, help="Number of environments.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device for training")
    parser.add_argument("--headless", action="store_true", help="Run simulation in headless mode")
    parser.add_argument("--logger", type=str, default="tensorboard", choices=["tensorboard", "wandb"], help="Logger to use")
    parser.add_argument("--normalize", action="store_true", default=False, help="Use VecNormalize wrapper")
    parser.add_argument("--checkpoint", type=str, default=None, help="Continue training from checkpoint.")
    parser.add_argument("--total_timesteps", type=int, default=None, help="Total timesteps to train")
    parser.add_argument("--save_freq", type=int, default=None, help="Save checkpoint every N steps")

parser = argparse.ArgumentParser(description="Train RL agent with SB3.")
add_sb3_args(parser)

task_name, original_argv = get_task_and_clean_args()
args_cli = parser.parse_args(original_argv[1:])

@hydra_task_config(task_name, "sb3_cfg_entry_point")
def main(env_cfg, agent_cfg):
    mp.set_start_method("spawn", force=True)
    
    if args_cli.headless:
        env_cfg.sim.headless = True
    
    num_envs = args_cli.num_envs or agent_cfg['num_envs']
    device = args_cli.device if args_cli.device != "cpu" else agent_cfg['device']
    save_freq = (args_cli.save_freq or agent_cfg.get('save_freq', 0)) * num_envs
    total_timesteps = args_cli.total_timesteps or agent_cfg.get('total_timesteps', 
                      agent_cfg.get('max_iterations', 1000) * agent_cfg.get('n_steps', 2048) * num_envs)
    
    print(f"Training {args_cli.task} for {total_timesteps:,} timesteps with {num_envs} envs")

    env_fns = [create_sb3_env(i, args_cli.task, env_cfg, agent_cfg['seed']) for i in range(num_envs)]
    vec_env = Sb3VecEnvWrapper.create_vec_env(env_fns, agent_cfg, normalize_obs=args_cli.normalize)

    log_dir = setup_logging_directory(agent_cfg['experiment_name'])

    wandb_run = None
    if args_cli.logger == "wandb":
        wandb_config = {
            "task": args_cli.task, "algorithm": "PPO", "num_envs": num_envs,
            "total_timesteps": total_timesteps, "learning_rate": agent_cfg['learning_rate'],
            "n_steps": agent_cfg['n_steps'], "device": device
        }
        task_clean = args_cli.task.lower().replace('-v0', '').replace('_', '-')
        wandb_run = setup_wandb_logging(
            project_name="AgxCave", experiment_name=agent_cfg['experiment_name'],
            config=wandb_config, run_name=f"ppo_{task_clean}_sb3",
            tags=["sb3", "ppo", task_clean]
        )

    if args_cli.checkpoint:
        model = PPO.load(args_cli.checkpoint, env=vec_env, device=device)
    else:
        model = PPO(
            policy=agent_cfg['policy'], env=vec_env, learning_rate=agent_cfg['learning_rate'],
            n_steps=agent_cfg['n_steps'], batch_size=agent_cfg['batch_size'], 
            n_epochs=agent_cfg['n_epochs'], gamma=agent_cfg['gamma'],
            gae_lambda=agent_cfg['gae_lambda'], clip_range=agent_cfg['clip_range'],
            ent_coef=agent_cfg['ent_coef'], vf_coef=agent_cfg['vf_coef'],
            max_grad_norm=agent_cfg['max_grad_norm'], verbose=1,
            tensorboard_log=log_dir if args_cli.logger == "tensorboard" else None,
            device=device
        )

    callbacks = []
    
    if save_freq > 0:
        checkpoint_callback = VecNormalizeCheckpointCallback(
            save_freq=save_freq, save_path=log_dir, name_prefix="model_checkpoint", verbose=1
        ) if args_cli.normalize else CheckpointCallback(
            save_freq=save_freq, save_path=log_dir, name_prefix="model_checkpoint", verbose=1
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
        except:
            pass


if __name__ == "__main__":
    main()