# Karam Daaboul | daaboul@fzi.de

import argparse
import logging
import multiprocessing as mp

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, LogEveryNTimesteps, EvalCallback, BaseCallback
from stable_baselines3.common.vec_env import VecVideoRecorder, VecNormalize

from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxrl.sb3 import (
    add_sb3_args,
    get_task_and_clean_args, 
    create_sb3_env,
    setup_logging_directory,
    Sb3VecEnvWrapper,
    setup_wandb_logging,
    get_wandb_callback,
    VecNormalizeCheckpointCallback
)
import agxcave.agxtasks  # noqa: F401 - task registration


# Parse CLI arguments and clean them for Hydra
parser = argparse.ArgumentParser(description="Train an RL agent with Stable-Baselines3.")
add_sb3_args(parser)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

task_name, original_argv = get_task_and_clean_args()
args_cli = parser.parse_args(original_argv[1:])

@hydra_task_config(task_name, "sb3_cfg_entry_point")
def main(env_cfg, agent_cfg):
    """Clean SB3 PPO training focused on training logic."""
    logger.info("Starting SB3 PPO training with AGX Cave environments")

    # Set multiprocessing method
    mp.set_start_method("spawn", force=True)
    
    # Override environment config for headless mode
    if args_cli.headless:
        env_cfg.sim.headless = True
    
    # Extract configuration with CLI overrides
    num_envs = args_cli.num_envs if args_cli.num_envs is not None else agent_cfg['num_envs']
    device = args_cli.device if args_cli.device != "cpu" else agent_cfg['device']  # Override if not default
    save_freq_steps = args_cli.save_freq if args_cli.save_freq is not None else agent_cfg.get('save_freq', 0)
    # Convert from steps to timesteps (steps × num_envs = timesteps)
    save_freq = save_freq_steps * num_envs if save_freq_steps > 0 else 0
    logger.info(f"Using save_freq: {save_freq} timesteps (every {save_freq_steps} steps × {num_envs} envs)")
    total_timesteps = agent_cfg.get('total_timesteps', 
                                   agent_cfg.get('max_iterations', 1000) * agent_cfg.get('n_steps', 2048) * num_envs)
    
    # Log configuration
    logger.info("Training Configuration:")
    logger.info(f"  - Task: {args_cli.task}")
    logger.info(f"  - Environments: {num_envs}")
    logger.info(f"  - Total timesteps: {total_timesteps:,}")
    logger.info(f"  - Device: {device}")
    logger.info(f"  - Headless: {args_cli.headless}")

    # Create vectorized environments using utility
    logger.info(f"Creating {num_envs} subprocess environments...")
    env_fns = [
        create_sb3_env(i, args_cli.task, env_cfg, agent_cfg['seed'])
        for i in range(num_envs)
    ]
    
    vec_env = Sb3VecEnvWrapper.create_vec_env(env_fns, agent_cfg, normalize_obs=args_cli.normalize)
    
    logger.info(f"Successfully created {vec_env.num_envs} environments")
    logger.info(f"Observation space: {vec_env.observation_space}")
    logger.info(f"Action space: {vec_env.action_space}")

    # Setup logging directory using utility
    log_dir = setup_logging_directory(agent_cfg['experiment_name'])
    logger.info(f"Logging to: {log_dir}")
    
    # Setup video recording if requested
    eval_env = None
    if args_cli.video:
        logger.info("Setting up video recording environment...")
        # Create a single evaluation environment for video recording
        eval_env_fn = create_sb3_env(0, args_cli.task, env_cfg, agent_cfg['seed'])
        eval_env = eval_env_fn()
        
        # Wrap with video recorder
        video_folder = f"{log_dir}/videos"
        eval_env = VecVideoRecorder(
            eval_env, 
            video_folder,
            record_video_trigger=lambda x: x % args_cli.video_interval == 0,
            video_length=args_cli.video_length,
            name_prefix="sb3_training"
        )
        logger.info(f"Video recording enabled - saving to {video_folder}")

    # Setup wandb if requested
    wandb_run = None
    if args_cli.logger == "wandb":
        # Prepare config for wandb
        wandb_config = {
            "task": args_cli.task,
            "algorithm": "PPO",
            "num_envs": num_envs,
            "total_timesteps": total_timesteps,
            "learning_rate": agent_cfg['learning_rate'],
            "n_steps": agent_cfg['n_steps'],
            "batch_size": agent_cfg['batch_size'],
            "n_epochs": agent_cfg['n_epochs'],
            "gamma": agent_cfg['gamma'],
            "device": device,
            "headless": args_cli.headless
        }
        
        # Create run name: use experiment_name if available, otherwise ppo_{task}_sb3
        task_clean = args_cli.task.lower().replace('-v0', '').replace('_', '-')
        default_run_name = f"ppo_{task_clean}_sb3"
        run_name = agent_cfg.get('experiment_name', default_run_name)
        
        wandb_run = setup_wandb_logging(
            project_name="agxcave",
            experiment_name=agent_cfg['experiment_name'],
            config=wandb_config,
            run_name=run_name,
            tags=["sb3", "ppo", task_clean]
        )

    # Create PPO model
    model_kwargs = {
        'policy': agent_cfg['policy'],
        'env': vec_env,
        'learning_rate': agent_cfg['learning_rate'],
        'n_steps': agent_cfg['n_steps'],
        'batch_size': agent_cfg['batch_size'],
        'n_epochs': agent_cfg['n_epochs'],
        'gamma': agent_cfg['gamma'],
        'gae_lambda': agent_cfg['gae_lambda'],
        'clip_range': agent_cfg['clip_range'],
        'ent_coef': agent_cfg['ent_coef'],
        'vf_coef': agent_cfg['vf_coef'],
        'max_grad_norm': agent_cfg['max_grad_norm'],
        'verbose': 1,
        'tensorboard_log': log_dir if args_cli.logger == "tensorboard" else None,
        'device': device
    }

    if args_cli.checkpoint:
        logger.info(f"Loading model from checkpoint: {args_cli.checkpoint}")
        model = PPO.load(args_cli.checkpoint, env=vec_env, device=device)
    else:
        logger.info("Creating new PPO model...")
        model = PPO(**model_kwargs)

    # Create callbacks
    callbacks = []
    
    if save_freq > 0:
        if args_cli.normalize:
            # Use custom callback that also saves VecNormalize statistics
            checkpoint_callback = VecNormalizeCheckpointCallback(
                save_freq=save_freq,
                save_path=log_dir,
                name_prefix="model_checkpoint",
                verbose=1
            )
        else:
            # Use standard checkpoint callback
            checkpoint_callback = CheckpointCallback(
                save_freq=save_freq,
                save_path=log_dir,
                name_prefix="model_checkpoint",
                verbose=1
            )
        callbacks.append(checkpoint_callback)
    
    # Add wandb callback if using wandb
    if args_cli.logger == "wandb" and wandb_run is not None:
        video_folder = f"{log_dir}/videos" if args_cli.video else None
        wandb_callback = get_wandb_callback(
            video_folder=video_folder,
            video_interval=args_cli.video_interval
        )
        if wandb_callback is not None:
            callbacks.append(wandb_callback)
    
    log_callback = LogEveryNTimesteps(n_steps=args_cli.log_interval)
    callbacks.append(log_callback)

    # Training summary
    logger.info("\n" + "="*60)
    logger.info("TRAINING SUMMARY")
    logger.info("="*60)
    logger.info(f"Task: {args_cli.task}")
    logger.info("Algorithm: PPO (Stable-Baselines3)")
    logger.info(f"Environments: {num_envs}")
    logger.info(f"Total timesteps: {total_timesteps:,}")
    logger.info(f"Learning rate: {agent_cfg['learning_rate']}")
    logger.info(f"Device: {device}")
    logger.info(f"Log directory: {log_dir}")
    logger.info("="*60)

    try:
        # Start training
        logger.info("Starting PPO training...")
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            tb_log_name="PPO_Training",
            progress_bar=True,
            log_interval=None,
        )
        
        # Save final model
        final_model_path = f"{log_dir}/final_model"
        logger.info(f"Saving final model to {final_model_path}")
        model.save(final_model_path)
        
        # Save VecNormalize statistics if used
        if args_cli.normalize and isinstance(vec_env, VecNormalize):
            logger.info("Saving final normalization statistics")
            vec_env.save(f"{log_dir}/vec_normalize.pkl")
        
        logger.info("Training completed successfully!")
        logger.info(f"Logs saved to: {log_dir}")
        
        if args_cli.logger == "tensorboard":
            logger.info(f"View results: tensorboard --logdir {log_dir}")
        elif args_cli.logger == "wandb" and wandb_run is not None:
            logger.info(f"View results: {wandb_run.url}")
        
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        raise
    finally:
        vec_env.close()
        
        # Clean up wandb
        if args_cli.logger == "wandb":
            try:
                import wandb
                wandb.finish()
            except:
                pass


if __name__ == "__main__":
    main()