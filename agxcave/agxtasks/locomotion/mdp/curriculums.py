import numpy as np

from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers import CurriculumTermCfg

from .commands.velocity_command import UniformVelocityCommand


class WalkingCurriculum(ManagerTermBase):
    """Expands velocity ranges and speeds up the gait cycle as the robot learns.

    ``cfg.params["initial_cycle_time"]`` selects the starting gait period in
    seconds; omitted values retain the 0.64-second training default.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        self.curriculum_threshold = 0.9
        self.curriculum_increment = 0.25
        self.cycle_decay_factor = 0.975
        self.max_lin_vel = 2.0
        self.min_lin_vel = -1.0
        self.min_cycle_time = 0.54872
        self.base_cycle_time = 0.64
        cycle_time = cfg.params.get("initial_cycle_time", self.base_cycle_time)
        if (
            isinstance(cycle_time, bool)
            or not isinstance(cycle_time, (int, float))
            or not np.isfinite(cycle_time)
            or cycle_time <= 0
        ):
            raise ValueError("initial_cycle_time must be a finite number greater than zero.")
        self.cycle_time = float(cycle_time)
        self.gait_phase_offset = 0.0

    def reset(self) -> None:
        """Randomize the gait phase while preserving curriculum progress."""
        self.gait_phase_offset = float(np.random.uniform(0.0, 1.0))

    def __call__(self, env: ManagerBasedEnv, **kwargs) -> dict[str, float]:
        cmd_term = env.command_manager.get_term("base_velocity")
        assert isinstance(cmd_term, UniformVelocityCommand)

        current_backward_limit = cmd_term.cfg.ranges.lin_vel_x[0]
        current_forward_limit = cmd_term.cfg.ranges.lin_vel_x[1]
        range_expanded = 0.0

        curriculum_enabled = cmd_term.cfg.curriculum
        truncated = bool(env.extras.get("truncated", False))
        episode_length = int(env.extras.get("episode_length", 0))

        # Only level up when the robot survives the full episode.
        # We keep >= 2000 as a relaxed sanity check rather than a brittle exact equality.
        if curriculum_enabled and truncated and episode_length >= 2000:
            ep_sums = getattr(env.reward_manager, "_episode_sums", {})

            tracking_term = "tracking_lin_vel_x"

            if tracking_term in ep_sums:
                weight = env.reward_manager.get_term_cfg(tracking_term).weight

                # RewardManager stores episode sums multiplied by dt, so divide by
                # (episode_length * step_dt) to recover mean weighted reward rate.
                mean_tracking_rew = ep_sums[tracking_term] / (episode_length * env.step_dt)
                reward_threshold = self.curriculum_threshold * weight

                if mean_tracking_rew >= reward_threshold:
                    new_min = max(current_backward_limit - self.curriculum_increment, self.min_lin_vel)
                    new_max = min(current_forward_limit + self.curriculum_increment, self.max_lin_vel)

                    if new_min != current_backward_limit or new_max != current_forward_limit:
                        range_expanded = 1.0

                    cmd_term.cfg.ranges.lin_vel_x = (new_min, new_max)
                    current_backward_limit = new_min
                    current_forward_limit = new_max

                    self.cycle_time = max(self.min_cycle_time, self.cycle_time * self.cycle_decay_factor)

        return {
            "vel_fwd": current_forward_limit,
            "vel_bwd": current_backward_limit,
            "cycle_t": self.cycle_time,
            "expanded": range_expanded,
        }
