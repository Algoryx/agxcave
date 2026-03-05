# Inspired by https://github.com/isaac-sim/IsaacLab/blob/main/isaaclab/rl/saferl/rl_cfg.py

from __future__ import annotations

from dataclasses import MISSING
from typing import Literal, Union

from agxcave.agxenvs.utils.configclass import configclass


@configclass
class SafeRlPpoActorCriticCfg:
    """Configuration for the PPO actor-critic networks."""

    class_name: str = "ActorCritic"
    """The policy class name. Default is ActorCritic."""

    actor_type: str = "gaussian"
    """Type of actor: 'gaussian' (stochastic, required for PPO) or 'deterministic'."""

    actor_kwargs: dict = MISSING
    """Actor-specific parameters (hidden_dims, activation, init_noise_std, noise_std_type)."""

    critic_kwargs: dict = MISSING
    """Critic-specific parameters (hidden_dims, activation)."""

@configclass
class SafeRlPpoActorCriticRecurrentCfg(SafeRlPpoActorCriticCfg):
    """Configuration for the PPO actor-critic networks with recurrent layers."""

    class_name: str = "ActorCriticRecurrent"
    """The policy class name. Default is ActorCriticRecurrent."""

    rnn_type: str = MISSING
    """The type of RNN to use. Either "lstm" or "gru"."""

    rnn_hidden_dim: int = MISSING
    """The dimension of the RNN layers."""

    rnn_num_layers: int = MISSING
    """The number of RNN layers."""

@configclass
class SafeRlP3oActorCriticCfg(SafeRlPpoActorCriticCfg):
    """Configuration for the P3O actor-critic networks."""
    
    class_name: str = "ActorCriticCost"
    """The policy class name. Default is ActorCriticCost."""
    
    critic_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the critic network."""


############################
# Algorithm configurations #
############################


@configclass
class SafeRlPpoAlgorithmCfg:
    """Configuration for the PPO algorithm."""

    class_name: str = "PPO"
    """The algorithm class name. Default is PPO."""

    num_learning_epochs: int = MISSING
    """The number of learning epochs per update."""

    num_mini_batches: int = MISSING
    """The number of mini-batches per update."""

    learning_rate: float = MISSING
    """The learning rate for the policy."""

    schedule: str = MISSING
    """The learning rate schedule."""

    gamma: float = MISSING
    """The discount factor."""

    lam: float = MISSING
    """The lambda parameter for Generalized Advantage Estimation (GAE)."""

    entropy_coef: float = MISSING
    """The coefficient for the entropy loss."""

    desired_kl: float = MISSING
    """The desired KL divergence."""

    max_grad_norm: float = MISSING
    """The maximum gradient norm."""

    value_loss_coef: float = MISSING
    """The coefficient for the value loss."""

    use_clipped_value_loss: bool = MISSING
    """Whether to use clipped value loss."""

    clip_param: float = MISSING
    """The clipping parameter for the policy."""

    normalize_advantage_per_mini_batch: bool = False
    """Whether to normalize the advantage per mini-batch. Default is False.

    If True, the advantage is normalized over the mini-batches only.
    Otherwise, the advantage is normalized over the entire collected trajectories.
    """

    #symmetry_cfg: SafeRlSymmetryCfg | None = None
    """The symmetry configuration. Default is None, in which case symmetry is not used."""

    #rnd_cfg: SafeRlRndCfg | None = None
    """The configuration for the Random Network Distillation (RND) module. Default is None,
    in which case RND is not used.
    """

    # estimator_cfg: SafeRlEstimatorCfg | None = None
    # """The configuration for the estimator module. Default is None,
    # in which case the estimator is not used.
    # """

@configclass
class SafeRlP3oAlgorithmCfg(SafeRlPpoAlgorithmCfg):
    """Configuration for the P3O algorithm."""

    class_name: str = "P3O"
    """The algorithm class name. Default is P3O."""
    
    kappa_max: Union[float, list[float]] = MISSING  
    """Maximum penalty factor(s)."""
    
    rho: float = 1.5
    """Penalty factor multiplier (ρ > 1)."""

    adaptive_penalty: bool = True
    """Whether to use adaptive penalty updates."""
    
    constraint_margin: float = 0.85
    """Constraint violation detection margin."""
    
    # Cost-specific parameters
    use_clipped_cost_loss: bool = True
    """Whether to use clipped cost value loss."""
    
    cost_loss_coef: float = 1.0
    """Coefficient for cost value loss."""
    
    #constraint_delay: int = 0
    """Iterations to delay constraint enforcement."""


@configclass
class SafeRlSacActorCriticCfg:
    """Configuration for the SAC actor-critic networks."""

    class_name: str = "SACActorCritic"
    """The policy class name. Default is SACActorCritic."""

    actor_kwargs: dict = MISSING
    """Actor network parameters (hidden_dims, activation)."""

    critic_kwargs: dict = MISSING
    """Q-function critic network parameters (hidden_dims, activation)."""

    num_critics: int = 2
    """Number of Q-function critics (twin critics). Default is 2."""


@configclass
class SafeRlSacAlgorithmCfg:
    """Configuration for the SAC algorithm."""

    class_name: str = "SAC"
    """The algorithm class name. Default is SAC."""

    actor_lr: float = MISSING
    """Learning rate for the actor (policy) network."""

    critic_lr: float = MISSING
    """Learning rate for the critic (Q-function) networks."""

    alpha_lr: float = MISSING
    """Learning rate for the entropy temperature parameter."""

    gamma: float = MISSING
    """Discount factor."""

    tau: float = MISSING
    """Soft update coefficient for target network (Polyak averaging)."""

    alpha: float = 0.2
    """Initial entropy temperature. Default is 0.2."""

    auto_entropy_tuning: bool = True
    """Whether to auto-tune the entropy temperature. Default is True."""

    target_entropy: Union[float, str, None] = None
    """Target entropy for auto-tuning alpha. None sets it to -dim(action_space). Default is None."""

    buffer_size: int = MISSING
    """Replay buffer capacity (moved to runner as max_size)."""

    batch_size: int = MISSING
    """Mini-batch size for each gradient update."""

    learning_starts: int = MISSING
    """Number of environment steps before learning begins (moved to runner as update_after)."""

    num_updates_per_step: int = 1
    """Number of gradient steps per environment step. Default is 1."""

    max_grad_norm: float = MISSING
    """Maximum gradient norm for clipping."""


#########################
# Runner configurations #
#########################


@configclass
class SafeRlOnPolicyRunnerCfg:
    """Configuration of the runner for on-policy algorithms."""

    seed: int = 42
    """The seed for the experiment. Default is 42."""

    device: str = "cuda:0"
    """The device for the rl-agent. Default is cuda:0."""

    num_steps_per_env: int = MISSING
    """The number of steps per environment per update."""

    max_iterations: int = MISSING
    """The maximum number of iterations."""

    empirical_normalization: bool = MISSING
    """Whether to use empirical normalization."""

    policy: SafeRlPpoActorCriticCfg | SafeRlPpoActorCriticRecurrentCfg | SafeRlP3oActorCriticCfg = MISSING
    """The policy configuration."""

    algorithm: SafeRlPpoAlgorithmCfg | SafeRlP3oAlgorithmCfg = MISSING
    """The algorithm configuration."""

    clip_actions: float | None = None
    """The clipping value for actions. If ``None``, then no clipping is done.

    .. note::
        This clipping is performed inside the :class:`SafeRlVecEnvWrapper` wrapper.
    """

    save_interval: int = MISSING
    """The number of iterations between saves."""

    experiment_name: str = MISSING
    """The experiment name."""

    run_name: str = ""
    """The run name. Default is empty string.

    The name of the run directory is typically the time-stamp at execution. If the run name is not empty,
    then it is appended to the run directory's name, i.e. the logging directory's name will become
    ``{time-stamp}_{run_name}``.
    """

    logger: Literal["tensorboard", "neptune", "wandb"] = "tensorboard"
    """The logger to use. Default is tensorboard."""

    neptune_project: str = "saferl"
    """The neptune project name. Default is "isaaclab"."""

    wandb_project: str = "saferl"
    """The wandb project name. Default is "isaaclab"."""

    resume: bool = False
    """Whether to resume. Default is False."""

    load_run: str = ".*"
    """The run directory to load. Default is ".*" (all).

    If regex expression, the latest (alphabetical order) matching run will be loaded.
    """

    load_checkpoint: str = "model_.*.pt"
    """The checkpoint file to load. Default is ``"model_.*.pt"`` (all).

    If regex expression, the latest (alphabetical order) matching file will be loaded.
    """


@configclass
class SafeRlOffPolicyRunnerCfg:
    """Configuration of the runner for off-policy algorithms (e.g. SAC)."""

    seed: int = 42
    """The seed for the experiment. Default is 42."""

    device: str = "cuda:0"
    """The device for the rl-agent. Default is cuda:0."""

    num_envs: int = MISSING
    """The number of parallel environments."""

    max_iterations: int = MISSING
    """The maximum number of training iterations (gradient updates)."""

    empirical_normalization: bool = False
    """Whether to use empirical normalization. Default is False."""

    reward_normalization: bool = False
    """Whether to normalize rewards by running std. Default is False."""

    policy: SafeRlSacActorCriticCfg = MISSING
    """The policy configuration."""

    algorithm: SafeRlSacAlgorithmCfg = MISSING
    """The algorithm configuration."""

    clip_actions: float | None = None
    """The clipping value for actions. If ``None``, then no clipping is done."""

    save_interval: int = MISSING
    """The number of iterations between saves."""

    log_interval: int = 1
    """The number of iterations between logs. Default is 1."""

    experiment_name: str = MISSING
    """The experiment name."""

    run_name: str = ""
    """The run name. Default is empty string.

    The name of the run directory is typically the time-stamp at execution. If the run name is not empty,
    then it is appended to the run directory's name, i.e. the logging directory's name will become
    ``{time-stamp}_{run_name}``.
    """

    logger: Literal["tensorboard", "neptune", "wandb"] = "tensorboard"
    """The logger to use. Default is tensorboard."""

    neptune_project: str = "saferl"
    """The neptune project name. Default is "isaaclab"."""

    wandb_project: str = "saferl"
    """The wandb project name. Default is "isaaclab"."""

    resume: bool = False
    """Whether to resume. Default is False."""

    load_run: str = ".*"
    """The run directory to load. Default is ".*" (all).

    If regex expression, the latest (alphabetical order) matching run will be loaded.
    """

    load_checkpoint: str = "model_.*.pt"
    """The checkpoint file to load. Default is ``"model_.*.pt"`` (all).

    If regex expression, the latest (alphabetical order) matching file will be loaded.
    """
