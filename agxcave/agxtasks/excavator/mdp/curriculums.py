# Curriculum functions for rock capturing task
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING, Dict, Tuple, Any
import numpy as np
from collections import deque

import torch

from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers import CurriculumTermCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Curriculum Term Classes
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class ExcavatorPositionCurriculum(ManagerTermBase):
    """
    Progressive curriculum for excavator starting positions.

    Starts with easier, more consistent starting positions and gradually
    introduces more challenging and variable initial configurations.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        # Curriculum parameters
        self.start_steps_per_env = cfg.params.get("start_steps_per_env", 50_000)
        self.end_steps_per_env = cfg.params.get("end_steps_per_env", 500_000)

        # Store current curriculum state
        self.current_difficulty = 0.0
        self.using_difficult_range = False

    def __call__(self, env: ManagerBasedEnv, **kwargs) -> Dict[str, float]:
        """Update excavator position curriculum based on training progress."""

        # Calculate curriculum progress based on steps per environment
        steps_per_env = env.total_step_count  # Assume this is already per-env steps
        progress = max(0.0, min(1.0,
                               (steps_per_env - self.start_steps_per_env) /
                               (self.end_steps_per_env - self.start_steps_per_env)))

        self.current_difficulty = progress

        # Get current and target ranges from event config
        current_ranges = env.cfg.events.reset_manipulator.params['position_range']
        limit_ranges = env.cfg.events.reset_manipulator.params['limit_range']

        # Interpolate toward limit ranges based on progress
        new_ranges = {}
        for joint_name in current_ranges:
            curr_min, curr_max = current_ranges[joint_name]
            limit_min, limit_max = limit_ranges[joint_name]

            # Interpolate max value toward limit
            new_max = curr_max + progress * (limit_max - curr_max)
            new_ranges[joint_name] = (curr_min, new_max)

        env.cfg.events.reset_manipulator.params['position_range'] = new_ranges

        return {
            "difficulty": progress,
        }

    def reset(self):
        """Reset curriculum state."""
        pass


class RockPositionCurriculum(ManagerTermBase):
    """
    Progressive curriculum for rock starting positions.

    Starts with rocks in easier positions (closer to excavator, consistent height)
    and gradually moves to more challenging positions.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        # Curriculum parameters
        self.start_steps_per_env = cfg.params.get("start_steps_per_env", 100_000)
        self.end_steps_per_env = cfg.params.get("end_steps_per_env", 600_000)

    def __call__(self, env: ManagerBasedEnv, **kwargs) -> Dict[str, float]:
        """Update rock position curriculum."""

        # Calculate progress
        steps_per_env = env.total_step_count
        progress = max(0.0, min(1.0,
                               (steps_per_env - self.start_steps_per_env) /
                               (self.end_steps_per_env - self.start_steps_per_env)))

        # Get current and target ranges from event config
        current_ranges = env.cfg.events.reset_stone.params['position_range']
        limit_ranges = env.cfg.events.reset_stone.params['limit_range']

        # Interpolate toward limit ranges based on progress
        new_ranges = {}
        for axis in current_ranges:
            curr_min, curr_max = current_ranges[axis]
            limit_min, limit_max = limit_ranges[axis]

            # Interpolate both min and max toward limits
            new_min = curr_min + progress * (limit_min - curr_min)
            new_max = curr_max + progress * (limit_max - curr_max)
            new_ranges[axis] = (new_min, new_max)

        env.cfg.events.reset_stone.params['position_range'] = new_ranges

        return {
            "progress": progress,
        }

    def reset(self):
        """Reset curriculum state."""
        pass


class RockReachDifficultyCurriculum(ManagerTermBase):
    """Curriculum that makes rock reaching progressively harder based on success."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.reach_difficulty = cfg.params.get("reach_difficulty", 0.6)
        self.episode_count = 0
        self.success_count = 0
        self.evaluation_interval = cfg.params.get("evaluation_interval", 100)

    def __call__(self, env: ManagerBasedEnv, **kwargs) -> Dict[str, float]:
        """Update difficulty based on success rate."""

        # Track episode completion
        if env.step_count == 0 and env.total_step_count > 0:
            self.episode_count += 1

            if env.extras.get("phase", 1) >= 2:
                self.success_count += 1

        # Update difficulty every N episodes based on success rate
        if self.episode_count > 0 and self.episode_count % self.evaluation_interval == 0:
            success_rate = self.success_count / self.evaluation_interval

            if success_rate > 0.7:  # If succeeding >70% of time, make harder
                self.reach_difficulty = max(0.3, self.reach_difficulty - 0.05)
            elif success_rate < 0.3:  # If succeeding <30% of time, make easier
                self.reach_difficulty = min(0.6, self.reach_difficulty + 0.05)

            # Reset counters
            self.success_count = 0

        # Set the difficulty on the environment for the reward function to use
        env.reach_difficulty = self.reach_difficulty

        return {
            "reach_difficulty": self.reach_difficulty,
        }

    def reset(self):
        """Reset curriculum state and phase tracking."""
        # Reset phase state at the beginning of each episode
        if hasattr(self._env, 'extras'):
            self._env.extras["phase"] = 1


class DifficultyCurriculum(ManagerTermBase):
    """ Curriculum which increments a difficulty based on success or not

    Looks for 'termination_reason' in env.extras, and keeps a rolling list
    of the last 'maxlen' success/fail, coded as 1/0.

    Increments env.difficulty positivly/negativly if
    1. the list is full
    2. mean is more/less than upgrade/downgrade level
    while we also make sure it is in the range [0, 1]

    The difficulty parameter can then be accessed from env.difficulty,
    for e.g. rewards or other terms.

    Alternativly, it can be accessed through
    env.extras['log']['Curriculum/<curriculum-name>/difficulty']
    where <curriculum-name> is the name of the CurriculumTermCfg instance
    in the CurriculumCfg.
    """
    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        # Get any already set difficulty, or use 0 by default.
        env.difficulty = cfg.params.get("difficulty", 0.0)
        # Get other parameters
        self.downgrade_level = cfg.params.get("downgrade_level", 0.3)
        self.upgrade_level = cfg.params.get("upgrade_level", 0.7)
        maxlen = cfg.params.get("maxlen", 10)
        self.increment = cfg.params.get("increment", 1/100.0)
        # Make instance of list
        self.success_list = deque(maxlen=maxlen)

    def __call__(self, env: ManagerBasedEnv, **kwargs) -> Dict[str, float]:
        """Update difficulty based on success rate."""

        if 'termination_reason' in env.extras:
            termination_reason = env.extras['termination_reason']
            termination_int = 1 if termination_reason == 'success' else 0
            self.success_list.append(termination_int)

        is_full = (len(self.success_list) == self.success_list.maxlen)
        mean = np.mean(self.success_list)

        # Increase or decrease difficulty
        if is_full and mean > self.upgrade_level:
            env.difficulty += self.increment
            self.success_list.clear()
        if is_full and mean < self.downgrade_level:
            env.difficulty -= self.increment
            self.success_list.clear()

        # Make sure difficulty is in [0, 1]
        env.difficulty = np.clip(env.difficulty, 0, 1)

        return {"difficulty": env.difficulty}

    def reset(self):
        """Reset curriculum state."""
        pass  # TODO: OK?

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Utility Functions for Curriculum
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def linear_weight_schedule(step_count: int,
                          start_weight: float,
                          end_weight: float,
                          start_steps: int = 1_000_000,
                          end_steps: int = 10_000_000,
                          num_envs: int = 20) -> float:
    """
    Linear interpolation schedule for weight changes.

    Args:
        step_count: Current step count
        start_weight: Initial weight value
        end_weight: Final weight value
        start_steps: Step count to start transitioning
        end_steps: Step count to finish transitioning
        num_envs: Number of environments (for per-env step calculation)

    Returns:
        Current weight value
    """
    steps_per_env = step_count
    if steps_per_env < start_steps / num_envs:
        return start_weight
    elif steps_per_env >= end_steps / num_envs:
        return end_weight
    else:
        progress = ((steps_per_env - start_steps / num_envs) /
                   ((end_steps - start_steps) / num_envs))
        return start_weight + progress * (end_weight - start_weight)


def exponential_difficulty_schedule(step_count: int,
                                  min_difficulty: float = 0.0,
                                  max_difficulty: float = 1.0,
                                  growth_rate: float = 0.001,
                                  start_steps: int = 1_000_000,
                                  num_envs: int = 20) -> float:
    """
    Exponential schedule for difficulty progression.

    Args:
        step_count: Current step count
        min_difficulty: Minimum difficulty (at start)
        max_difficulty: Maximum difficulty (asymptote)
        growth_rate: Rate of exponential growth
        start_steps: Steps to start curriculum
        num_envs: Number of environments

    Returns:
        Current difficulty level
    """
    steps_per_env = step_count
    if steps_per_env < start_steps / num_envs:
        return min_difficulty

    progress_steps = steps_per_env - start_steps / num_envs
    difficulty = min_difficulty + (max_difficulty - min_difficulty) * (
        1 - math.exp(-growth_rate * progress_steps))

    return min(difficulty, max_difficulty)
