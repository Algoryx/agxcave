"""Episode-based roughness progression for H1 locomotion on deformable terrain."""

from collections import deque
from math import isfinite
from typing import cast

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers import CurriculumTermCfg
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.terrains import HeightfieldGeneratorCfg


class TerrainDifficultyCurriculum(ManagerTermBase):
    """Change recipe amplitude using completed episodes, without changing rewards.

    A success is a full timeout without a simultaneous failure, with each
    normalized tracking reward meeting its configured threshold. Falls count
    as failures; startup, manual resets and short timeouts do not count. Each
    environment owns its window and level, which survive episode resets.
    """

    # Yaw rewards add pelvis and torso tracking, each with maximum one.
    _tracking_maxima = {"tracking_lin_vel_x": 1.0, "tracking_lin_vel_y": 1.0, "tracking_ang_vel": 2.0}

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.enabled = cfg.params.get("enabled", True)
        if not isinstance(self.enabled, bool):
            raise ValueError("Terrain curriculum enabled must be a boolean.")
        self.difficulty = cast(float, cfg.params.get("initial_difficulty", 0.0))
        self.max_difficulty = cast(float, cfg.params.get("max_difficulty", 5.0))
        self.difficulty_step = cast(float, cfg.params.get("difficulty_step", 0.5))
        self.min_episode_steps = cast(int, cfg.params.get("min_episode_steps", 2000))
        window_size = cast(int, cfg.params.get("window_size", 5))
        self.promote_success_rate = cast(float, cfg.params.get("promote_success_rate", 0.8))
        self.demote_success_rate = cast(float, cfg.params.get("demote_success_rate", 0.2))
        self.tracking_thresholds = cast(
            dict[str, float],
            cfg.params.get(
                "tracking_thresholds",
                {"tracking_lin_vel_x": 0.8, "tracking_lin_vel_y": 0.7, "tracking_ang_vel": 0.7},
            ),
        )
        if not all(isfinite(value) for value in (self.difficulty, self.max_difficulty, self.difficulty_step)):
            raise ValueError("Terrain curriculum difficulty settings must be finite.")
        if not 0.0 <= self.difficulty <= self.max_difficulty or self.difficulty_step <= 0.0:
            raise ValueError("Terrain curriculum requires 0 <= initial <= maximum difficulty and a positive step.")
        for name, value in (("window_size", window_size), ("min_episode_steps", self.min_episode_steps)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"Terrain curriculum {name} must be a positive integer.")
        if not 0.0 <= self.demote_success_rate < self.promote_success_rate <= 1.0:
            raise ValueError("Terrain curriculum requires 0 <= demotion rate < promotion rate <= 1.")
        if not self.tracking_thresholds or any(
            name not in self._tracking_maxima or not isfinite(value) or not 0.0 < value <= 1.0
            for name, value in self.tracking_thresholds.items()
        ):
            raise ValueError("Terrain curriculum tracking thresholds must name supported terms and lie in (0, 1].")
        if env.reward_manager is None:
            raise ValueError("Terrain curriculum requires tracking rewards.")
        for name in self.tracking_thresholds:
            if env.reward_manager.get_term_cfg(name).weight <= 0.0:
                raise ValueError(f"Terrain curriculum requires a positive weight for {name!r}.")

        terrain = env.scene.terrain
        if terrain is None or not terrain.cfg.regenerate_each_episode:
            raise ValueError("Terrain curriculum requires terrain with regenerate_each_episode=True.")
        source_cfg = terrain.cfg.heightfield
        if not isinstance(source_cfg, HeightfieldGeneratorCfg):
            raise ValueError("Terrain curriculum requires a generated heightfield.")
        self._recipe = source_cfg.recipe
        self._apply_difficulty()
        self._recent_success: deque[bool] = deque(maxlen=window_size)
        self._last_scored_step = 0

    def _apply_difficulty(self) -> None:
        if self._recipe.set_parameter("difficulty", self.difficulty) == 0:
            raise ValueError("Terrain curriculum recipe must contain a configurable difficulty field.")

    def __call__(self, env: ManagerBasedEnv, **_params: object) -> dict[str, float]:
        previous_difficulty = self.difficulty
        steps = int(env.extras.get("episode_length", 0))
        terminated = bool(env.extras.get("terminated", False))
        truncated = bool(env.extras.get("truncated", False))
        # A reset can be repeated without stepping, while extras still describe
        # the old episode. Never score that completed episode twice.
        scored = self.enabled and env.total_step_count > self._last_scored_step and (terminated or truncated)
        scored = scored and (terminated or steps >= self.min_episode_steps)
        success = False
        scores: dict[str, float] = {}
        if scored:
            self._last_scored_step = env.total_step_count
            reward_manager = env.reward_manager
            if reward_manager is None:
                raise ValueError("Terrain curriculum requires tracking rewards.")
            duration = steps * env.step_dt
            if duration > 0.0:
                for name in self.tracking_thresholds:
                    weight = reward_manager.get_term_cfg(name).weight
                    # Episode sums contain weight * dt. Normalize yaw by its
                    # two components as well, so thresholds are fractions of max.
                    scores[name] = float(reward_manager._episode_sums[name]) / (
                        duration * weight * self._tracking_maxima[name]
                    )
            success = (
                truncated
                and not terminated
                and steps >= self.min_episode_steps
                and all(
                    isfinite(scores.get(name, float("nan"))) and scores[name] >= threshold
                    for name, threshold in self.tracking_thresholds.items()
                )
            )
            self._recent_success.append(success)

        window_episodes = len(self._recent_success)
        success_rate = sum(self._recent_success) / window_episodes if window_episodes else 0.0
        if scored and window_episodes == self._recent_success.maxlen:
            if success_rate >= self.promote_success_rate:
                self.difficulty = min(self.max_difficulty, self.difficulty + self.difficulty_step)
            elif success_rate <= self.demote_success_rate:
                self.difficulty = max(0.0, self.difficulty - self.difficulty_step)
            if self.difficulty != previous_difficulty:
                self._recent_success.clear()

        self._apply_difficulty()
        return {
            "difficulty": self.difficulty,
            "episode_difficulty": previous_difficulty,
            "episode_scored": float(scored),
            "episode_success": float(success),
            "success_rate": success_rate,
            "window_episodes": float(window_episodes),
            "promoted": float(self.difficulty > previous_difficulty),
            "demoted": float(self.difficulty < previous_difficulty),
            **{f"tracking_fraction/{name}": value for name, value in scores.items()},
        }
