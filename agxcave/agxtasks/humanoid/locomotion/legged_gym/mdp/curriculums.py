from typing import Dict
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers import CurriculumTermCfg


class walking_curriculum(ManagerTermBase):
    """Expands velocity ranges and speeds up the gait cycle as the robot learns."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        # Match Omar's curriculum settings
        self.curriculum_threshold = 0.9
        self.curriculum_increment = 0.5
        self.max_lin_vel = 2.0
        self.min_lin_vel = -1.0
        self.min_cycle_time = 0.54872
        self.base_cycle_time = 0.64

    def __call__(self, env: ManagerBasedEnv, **kwargs) -> Dict[str, float]:
        cmd_term = env.command_manager.get_term("base_velocity")

        current_backward_limit = cmd_term.cfg.ranges.lin_vel_x[0]
        current_forward_limit = cmd_term.cfg.ranges.lin_vel_x[1]
        range_expanded = 0.0

        curriculum_enabled = getattr(cmd_term.cfg, "curriculum", True)
        truncated = bool(env.extras.get("truncated", False))
        episode_length = int(env.extras.get("episode_length", 0))

        # Match Omar's intent: only level up when the robot survives the full episode.
        # We keep >= 2000 as a relaxed sanity check rather than a brittle exact equality.
        if curriculum_enabled and truncated and episode_length >= 2000:
            ep_sums = getattr(env.reward_manager, "_episode_sums", {})

            if "tracking_lin_vel" in ep_sums:
                weight = env.reward_manager.get_term_cfg("tracking_lin_vel").weight

                # RewardManager stores episode sums multiplied by dt, so divide by
                # (episode_length * step_dt) to recover Omar's mean per-step reward.
                mean_tracking_rew = ep_sums["tracking_lin_vel"] / (episode_length * env.step_dt)
                reward_threshold = self.curriculum_threshold * weight

                if mean_tracking_rew >= reward_threshold:
                    new_min = max(current_backward_limit - self.curriculum_increment, self.min_lin_vel)
                    new_max = min(current_forward_limit + self.curriculum_increment, self.max_lin_vel)

                    if new_min != current_backward_limit or new_max != current_forward_limit:
                        range_expanded = 1.0

                    cmd_term.cfg.ranges.lin_vel_x = (new_min, new_max)
                    current_backward_limit = new_min
                    current_forward_limit = new_max

                    current_cycle = getattr(env, "cycle_time", self.base_cycle_time)
                    env.cycle_time = max(self.min_cycle_time, current_cycle * 0.95)

        return {
            "curriculum/max_commanded_lin_vel_forward": current_forward_limit,
            "curriculum/max_commanded_lin_vel_backward": current_backward_limit,
            "curriculum/gait_cycle_time": getattr(env, "cycle_time", self.base_cycle_time),
            "curriculum/range_expanded": range_expanded,
        }
