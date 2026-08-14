from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxrl.saferl import (
    SafeRlOnPolicyRunnerCfg,
    SafeRlPpoActorCriticCfg,
    SafeRlPpoAlgorithmCfg,
)


@configclass
class BasePPORunnerCfg(SafeRlOnPolicyRunnerCfg):
    num_envs = 16
    num_steps_per_env = 1024
    max_iterations = 4000
    save_interval = 50
    experiment_name = "franka_lift"
    empirical_normalization = False
    clip_actions = 3.5
    policy = SafeRlPpoActorCriticCfg(
        actor_type="gaussian",
        actor_kwargs={
            "hidden_dims": [256, 128, 64],
            "activation": "elu",
            "init_noise_std": 1.0,
            "noise_std_type": "scalar",
        },
        critic_kwargs={
            "hidden_dims": [256, 128, 64],
            "activation": "elu",
        },
    )
    algorithm = SafeRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.98,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
