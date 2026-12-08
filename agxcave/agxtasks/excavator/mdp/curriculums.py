"""Curricula for the excavator tasks."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, cast

from agxcave.agxenvs.mdp.curriculums import DifficultyCurriculum
from agxcave.agxenvs.mdp.events import update_terrain_difficulty
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers import CurriculumTermCfg, EventTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


class BucketFillingDifficultyCurriculum(DifficultyCurriculum):
    """Synchronize terrain generation inputs before the scene resets."""

    def __call__(self, env: ManagerBasedEnv, **kwargs) -> Dict[str, float]:
        state = super().__call__(env, **kwargs)
        update_terrain_difficulty(env, terrain_cfg=SceneEntityCfg(name="terrain"))
        return state


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Curriculum Term Classes
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def _read_finite_ranges(event_cfg: EventTermCfg, param: str) -> dict[str, tuple[float, float]]:
    """Snapshot the configured bounds before the curriculum changes the live event."""
    ranges = cast(dict[str, tuple[float, float]], event_cfg.params[param])
    snapshot = {}
    for name, (first, second) in ranges.items():
        if not math.isfinite(first) or not math.isfinite(second):
            raise ValueError(f"{param} bounds for '{name}' must be finite.")
        snapshot[name] = (first, second)
    return snapshot


class ExcavatorPositionCurriculum(ManagerTermBase):
    """
    Progressive curriculum for excavator starting positions.

    Starts with easier, more consistent starting positions and gradually
    introduces more challenging and variable initial configurations.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        # Curriculum parameters
        self.start_steps_per_env = cast(int, cfg.params.get("start_steps_per_env", 50_000))
        self.end_steps_per_env = cast(int, cfg.params.get("end_steps_per_env", 500_000))
        robot_cfg = cast(SceneEntityCfg, cfg.params["robot_cfg"])
        self.robot = env.scene.articulations[robot_cfg.name]

        # The event manager is constructed after the curriculum manager.
        self._initial_ranges: dict[str, tuple[float, float]] | None = None
        self.current_difficulty = 0.0

    def __call__(self, env: ManagerBasedEnv, **kwargs) -> Dict[str, float]:
        """Update excavator position curriculum based on training progress."""
        progress = linear_weight_schedule(
            env.total_step_count,
            0.0,
            1.0,
            self.start_steps_per_env,
            self.end_steps_per_env,
            num_envs=1,
        )
        if env.event_manager is None:
            raise ValueError("The excavator position curriculum requires the 'randomize_attachment' reset event.")
        event_cfg = env.event_manager.get_term_cfg("randomize_attachment")
        if self._initial_ranges is None:
            self._initial_ranges = _read_finite_ranges(event_cfg, "position_range")

        limit_ranges = self.robot.joint_interface.joint_range_limits(list(self._initial_ranges))
        new_ranges = self._initial_ranges.copy()
        for joint_name, (first, second) in self._initial_ranges.items():
            lower, upper = sorted((first, second))
            _, limit = limit_ranges[joint_name]
            if math.isfinite(limit) and limit > upper:
                new_upper = (1.0 - progress) * upper + progress * limit
                # Preserve sampling order for ranges configured with descending bounds.
                new_ranges[joint_name] = (new_upper, lower) if first > second else (lower, new_upper)

        event_cfg.params["position_range"] = new_ranges
        self.current_difficulty = progress
        return {"difficulty": progress}


class RockPositionCurriculum(ManagerTermBase):
    """
    Progressive curriculum for rock starting positions.

    Starts with rocks in easier positions (closer to excavator, consistent height)
    and gradually moves to more challenging positions.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        # Curriculum parameters
        self.start_steps_per_env = cast(int, cfg.params.get("start_steps_per_env", 100_000))
        self.end_steps_per_env = cast(int, cfg.params.get("end_steps_per_env", 600_000))
        self._initial_ranges: dict[str, tuple[float, float]] | None = None

    def __call__(self, env: ManagerBasedEnv, **kwargs) -> Dict[str, float]:
        """Update rock position curriculum."""
        progress = linear_weight_schedule(
            env.total_step_count,
            0.0,
            1.0,
            self.start_steps_per_env,
            self.end_steps_per_env,
            num_envs=1,
        )
        if env.event_manager is None:
            raise ValueError("The rock position curriculum requires the 'reset_stone' reset event.")
        event_cfg = env.event_manager.get_term_cfg("reset_stone")
        if self._initial_ranges is None:
            self._initial_ranges = _read_finite_ranges(event_cfg, "position_range")
        limit_ranges = _read_finite_ranges(event_cfg, "limit_range")

        new_ranges = {}
        for axis, (lower, upper) in self._initial_ranges.items():
            limit_min, limit_max = limit_ranges[axis]
            new_min = (1.0 - progress) * lower + progress * limit_min
            new_max = (1.0 - progress) * upper + progress * limit_max
            new_ranges[axis] = (new_min, new_max)

        event_cfg.params["position_range"] = new_ranges
        return {"progress": progress}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Utility Functions for Curriculum
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def linear_weight_schedule(
    step_count: int,
    start_weight: float,
    end_weight: float,
    start_steps: int = 1_000_000,
    end_steps: int = 10_000_000,
    num_envs: int = 20,
) -> float:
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
        progress = (steps_per_env - start_steps / num_envs) / ((end_steps - start_steps) / num_envs)
        return start_weight + progress * (end_weight - start_weight)


def exponential_difficulty_schedule(
    step_count: int,
    min_difficulty: float = 0.0,
    max_difficulty: float = 1.0,
    growth_rate: float = 0.001,
    start_steps: int = 1_000_000,
    num_envs: int = 20,
) -> float:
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
    difficulty = min_difficulty + (max_difficulty - min_difficulty) * (1 - math.exp(-growth_rate * progress_steps))

    return min(difficulty, max_difficulty)
