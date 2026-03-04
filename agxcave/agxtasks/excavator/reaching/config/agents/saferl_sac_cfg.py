from agxcave.agxenvs.utils.configclass import configclass                                                                                                                                                                                    
from agxcave.agxrl.saferl import SafeRlOffPolicyRunnerCfg, SafeRlSacActorCriticCfg, SafeRlSacAlgorithmCfg                                                                                                                                    
                                                                                                                                                                                                                                            
                
@configclass                                                                                                                                                                                                                                 
class BaseSACRunnerCfg(SafeRlOffPolicyRunnerCfg):
    num_envs = 16
    max_iterations = 100000
    save_interval = 10000
    empirical_normalization = False
    max_size = 1_000_000
    start_random_steps = 5000
    update_after = 1000
    update_every = 1
    num_steps_per_env = 1
    policy = SafeRlSacActorCriticCfg(
        actor_kwargs={
            "hidden_dims": [256, 256, 128],
            "activation": "elu",
        },
        critic_kwargs={
            "hidden_dims": [256, 256, 128],
            "activation": "elu",
        },
        num_critics=2,
    )
    algorithm = SafeRlSacAlgorithmCfg(
        actor_lr=3.0e-4,
        critic_lr=3.0e-4,
        alpha_lr=3.0e-4,
        gamma=0.99,
        tau=0.02,
        alpha=0.2,
        auto_entropy_tuning=True,
        target_entropy=None,
        batch_size=256,
        num_updates_per_step=4,
        max_grad_norm=1.0,
    )

