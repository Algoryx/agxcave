"""H1 soil curriculum scoring, reset order and actual terrain regeneration."""

from types import SimpleNamespace
from typing import cast

import agx
import agxSDK
import numpy as np
import pytest
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers import CurriculumTermCfg, RewardTermCfg
from agxcave.agxenvs.managers.curriculum_manager import CurriculumManager
from agxcave.agxenvs.managers.reward_manager import RewardManager
from agxcave.agxenvs.terrains import HeightfieldGeneratorCfg
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import AndSetDifficulty, FlatCfg
from agxcave.agxenvs.terrains.heightfield_source import HeightfieldData, HeightfieldGenerator
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxtasks.locomotion.config.unitree_h1.deformable_locomotion_cfg import (
    DeformableCurriculumCfg,
    DeformableLocomotionEnvCfg,
)
from agxcave.agxtasks.locomotion.mdp.terrain_curriculum import TerrainDifficultyCurriculum


def _perfect_tracking(env: ManagerBasedEnv) -> torch.Tensor:
    return torch.tensor(1.0)


def _perfect_yaw_tracking(env: ManagerBasedEnv) -> torch.Tensor:
    return torch.tensor(2.0)


def _terrain_curriculum_cfg(**overrides: object) -> CurriculumTermCfg:
    cfg = DeformableCurriculumCfg().terrain_prog
    cfg.params.update(overrides)
    return cfg


@pytest.fixture
def curriculum_env() -> ManagerBasedEnv:
    terrain_cfg = DeformableTerrainCfg(
        regenerate_each_episode=True,
        heightfield=HeightfieldGeneratorCfg(recipe=FlatCfg() + AndSetDifficulty()),
    )
    # Only the scene terrain's configuration is read in scoring tests. Native
    # terrain application and the full reset chain are tested below separately.
    terrain = cast(DeformableTerrain, SimpleNamespace(cfg=terrain_cfg))
    env = cast(
        ManagerBasedEnv,
        SimpleNamespace(scene=SimpleNamespace(terrain=terrain), extras={}, total_step_count=0, step_dt=0.02),
    )
    env.reward_manager = RewardManager(
        SimpleNamespace(
            tracking_lin_vel_x=RewardTermCfg(func=_perfect_tracking, weight=1.4),
            tracking_lin_vel_y=RewardTermCfg(func=_perfect_tracking, weight=1.0),
            tracking_ang_vel=RewardTermCfg(func=_perfect_tracking, weight=2.5),
        ),
        env,
    )
    env.curriculum_manager = CurriculumManager({"terrain_prog": _terrain_curriculum_cfg()}, env)
    return env


def _episode(
    env: ManagerBasedEnv,
    *,
    fractions: tuple[float, float, float] = (1.0, 1.0, 1.0),
    steps: int = 2000,
    terminated: bool = False,
    truncated: bool = True,
) -> dict[str, float]:
    env.total_step_count += max(steps, 1)
    env.extras.update(episode_length=steps, terminated=terminated, truncated=truncated)
    reward_manager = cast(RewardManager, env.reward_manager)
    for name, maximum, fraction in zip(
        ("tracking_lin_vel_x", "tracking_lin_vel_y", "tracking_ang_vel"), (1.0, 1.0, 2.0), fractions, strict=True
    ):
        reward_manager._episode_sums[name] = (
            fraction * maximum * reward_manager.get_term_cfg(name).weight * steps * env.step_dt
        )
    manager = cast(CurriculumManager, env.curriculum_manager)
    manager.compute()
    return manager.reset()


def _term(env: ManagerBasedEnv) -> TerrainDifficultyCurriculum:
    return cast(TerrainDifficultyCurriculum, cast(CurriculumManager, env.curriculum_manager).get_term("terrain_prog"))


def test_initial_reset_does_not_count_and_normal_resets_preserve_window(curriculum_env: ManagerBasedEnv) -> None:
    manager = cast(CurriculumManager, curriculum_env.curriculum_manager)
    manager.compute()
    logs = manager.reset()
    assert logs["Curriculum/terrain_prog/window_episodes"] == 0.0
    for expected in range(1, 5):
        logs = _episode(curriculum_env)
        assert logs["Curriculum/terrain_prog/window_episodes"] == expected
        assert _term(curriculum_env).difficulty == 0.0
    logs = _episode(curriculum_env, fractions=(0.0, 0.0, 0.0))
    assert logs["Curriculum/terrain_prog/success_rate"] == 0.8
    assert logs["Curriculum/terrain_prog/promoted"] == 1.0
    assert _term(curriculum_env).difficulty == 0.5
    # A new level needs a fresh window, not four old successes counted again.
    logs = _episode(curriculum_env)
    assert logs["Curriculum/terrain_prog/window_episodes"] == 1.0
    assert _term(curriculum_env).difficulty == 0.5


@pytest.mark.parametrize("fractions", [(0.79, 1.0, 1.0), (1.0, 0.69, 1.0), (1.0, 1.0, 0.39), (float("nan"), 1.0, 1.0)])
def test_survival_without_each_tracking_threshold_cannot_promote(
    curriculum_env: ManagerBasedEnv, fractions: tuple[float, float, float]
) -> None:
    logs = _episode(curriculum_env, fractions=fractions)
    for _ in range(4):
        logs = _episode(curriculum_env, fractions=fractions)
    assert logs["Curriculum/terrain_prog/episode_success"] == 0.0
    assert _term(curriculum_env).difficulty == 0.0


def test_tracking_scores_remove_dt_weight_and_both_yaw_components(curriculum_env: ManagerBasedEnv) -> None:
    fractions = (0.85, 0.75, 0.72)
    logs = _episode(curriculum_env, fractions=fractions)
    for name, fraction in zip(("tracking_lin_vel_x", "tracking_lin_vel_y", "tracking_ang_vel"), fractions, strict=True):
        assert logs[f"Curriculum/terrain_prog/tracking_fraction/{name}"] == pytest.approx(fraction)
    assert logs["Curriculum/terrain_prog/episode_success"] == 1.0


@pytest.mark.parametrize(
    "steps,terminated,truncated,expected_count",
    [(1999, False, True, 0), (2000, False, False, 0), (2000, True, True, 1), (25, True, False, 1)],
)
def test_only_full_nonfailure_timeouts_are_successes(
    curriculum_env: ManagerBasedEnv, steps: int, terminated: bool, truncated: bool, expected_count: int
) -> None:
    logs = _episode(curriculum_env, steps=steps, terminated=terminated, truncated=truncated)
    assert logs["Curriculum/terrain_prog/window_episodes"] == expected_count
    assert logs["Curriculum/terrain_prog/episode_success"] == 0.0
    assert _term(curriculum_env).difficulty == 0.0


def test_repeated_reset_without_steps_does_not_rescore_an_episode(curriculum_env: ManagerBasedEnv) -> None:
    _episode(curriculum_env)
    manager = cast(CurriculumManager, curriculum_env.curriculum_manager)
    for _ in range(10):
        manager.compute()
        logs = manager.reset()
        assert logs["Curriculum/terrain_prog/episode_scored"] == 0.0
        assert logs["Curriculum/terrain_prog/window_episodes"] == 1.0
    assert _term(curriculum_env).difficulty == 0.0


def test_demotion_and_saturation_respect_level_bounds(curriculum_env: ManagerBasedEnv) -> None:
    curriculum_env.curriculum_manager = CurriculumManager(
        {"terrain_prog": _terrain_curriculum_cfg(initial_difficulty=4.8)},
        curriculum_env,
    )
    for _ in range(10):
        _episode(curriculum_env)
        assert 0.0 <= _term(curriculum_env).difficulty <= 5.0
    assert _term(curriculum_env).difficulty == 5.0
    logs = _episode(curriculum_env, steps=50, terminated=True, truncated=False)
    for _ in range(3):
        logs = _episode(curriculum_env, steps=50, terminated=True, truncated=False)
    assert logs["Curriculum/terrain_prog/demoted"] == 1.0
    assert _term(curriculum_env).difficulty == 4.5
    for _ in range(50):
        _episode(curriculum_env, steps=50, terminated=True, truncated=False)
        assert _term(curriculum_env).difficulty >= 0.0
    assert _term(curriculum_env).difficulty == 0.0


@pytest.mark.parametrize(
    "params",
    [
        {"difficulty_step": 0.0},
        {"max_difficulty": float("inf")},
        {"initial_difficulty": -0.1},
        {"window_size": 0},
        {"window_size": 1.5},
        {"min_episode_steps": True},
        {"promote_success_rate": 0.1, "demote_success_rate": 0.2},
        {"tracking_thresholds": {"unknown": 0.5}},
        {"tracking_thresholds": {"tracking_lin_vel_x": float("nan")}},
    ],
)
def test_invalid_threshold_configuration_is_rejected(
    curriculum_env: ManagerBasedEnv, params: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="Terrain curriculum"):
        CurriculumManager({"terrain_prog": _terrain_curriculum_cfg(**params)}, curriculum_env)


def test_cached_or_unscalable_terrain_cannot_silently_ignore_curriculum(curriculum_env: ManagerBasedEnv) -> None:
    terrain = cast(DeformableTerrain, curriculum_env.scene.terrain)
    terrain.cfg.regenerate_each_episode = False
    with pytest.raises(ValueError, match="regenerate_each_episode=True"):
        TerrainDifficultyCurriculum(_terrain_curriculum_cfg(), curriculum_env)
    terrain.cfg.regenerate_each_episode = True
    terrain.cfg.heightfield = HeightfieldGeneratorCfg(recipe=FlatCfg())
    with pytest.raises(ValueError, match="configurable difficulty"):
        TerrainDifficultyCurriculum(_terrain_curriculum_cfg(), curriculum_env)


def test_promotion_regenerates_native_heights_before_reward_reset_without_rebuilding_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generated_levels: list[float] = []

    def generate(
        source: HeightfieldGenerator,
        *,
        resolution: tuple[int, int],
        size: tuple[float, float],
        rng: np.random.Generator,
    ) -> HeightfieldData:
        # Deterministic heights isolate reset ordering from random Octaves shape.
        level = float(next(value for name, value in source.cfg.recipe.modules if name == "Scale"))
        generated_levels.append(level)
        sx, sy = size
        return HeightfieldData(
            np.full(resolution, level * 0.02), np.zeros(2), np.array([-sx / 2, sx / 2, -sy / 2, sy / 2])
        )

    monkeypatch.setattr(HeightfieldGenerator, "generate", generate)
    cfg = DeformableLocomotionEnvCfg()
    cfg.sim.headless = True
    cfg.sim.render_interval = 0
    cfg.scene.robot.plx_cfg.visible = False
    cfg.scene.terrain.num_elements_x = cfg.scene.terrain.num_elements_y = 41
    cfg.scene.terrain.element_size = 0.05
    cfg.scene.terrain.max_depth = 0.3
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg)
        cleanup.callback(env.close)
        terrain = cast(DeformableTerrain, env.scene.terrain)
        robot = env.scene.articulations["robot"]
        tools = agxSDK.TerrainToolInstanceRefVector()
        assert robot.assembly.collect(tools) == 2
        env.reset(seed=123)
        assert generated_levels == [0.0, 0.0]
        assert terrain.terrain.getHeight(agx.Vec2i64(20, 20)) == pytest.approx(0.0)
        # These episodes are injected statistics, not 10,000 physics steps.
        # The real reset chain must consume them before RewardManager clears them.
        for _ in range(5):
            env.total_step_count += 2000
            env.extras.update(episode_length=2000, terminated=False, truncated=True)
            env.step_count = 2000
            reward_manager = cast(RewardManager, env.reward_manager)
            for name in ("tracking_lin_vel_x", "tracking_lin_vel_y", "tracking_ang_vel"):
                tracking = _perfect_yaw_tracking if name == "tracking_ang_vel" else _perfect_tracking
                term_cfg = reward_manager.get_term_cfg(name).replace(func=tracking, params={})
                reward_manager.set_term_cfg(name, term_cfg)
            reward_manager.compute(dt=2000 * env.step_dt)
            env.reset()
        assert _term(env).difficulty == 0.5
        assert generated_levels == [0.0] * 6 + [0.5]
        assert env.extras["log"]["Curriculum/terrain_prog/promoted"] == 1.0
        assert terrain.terrain.getHeight(agx.Vec2i64(20, 20)) == pytest.approx(0.01)
        assert terrain.terrain.getTerrainGridControl().getSurfaceCompaction(agx.Vec2i64(20, 20)) == pytest.approx(0.85)
        after = agxSDK.TerrainToolInstanceRefVector()
        assert robot.assembly.collect(after) == 2
        assert [tool.getUuid() for tool in after] == [tool.getUuid() for tool in tools]
        env.reset()
        assert _term(env).difficulty == 0.5
    assert all(tool.getSimulation() is None for tool in tools)


def test_actual_octaves_generator_reads_updated_recipe_difficulty() -> None:
    terrain_cfg = DeformableLocomotionEnvCfg().scene.terrain
    source_cfg = cast(HeightfieldGeneratorCfg, terrain_cfg.heightfield)
    source = HeightfieldGenerator(source_cfg)

    def heights_at(difficulty: float) -> np.ndarray:
        assert source_cfg.recipe.set_parameter("difficulty", difficulty) == 1
        return source.generate(resolution=(21, 21), size=(4.0, 4.0), rng=np.random.default_rng(123)).heights.copy()

    np.testing.assert_array_equal(heights_at(0.0), np.zeros((21, 21)))
    half = heights_at(0.5)
    full = heights_at(1.0)
    assert np.ptp(full) > 0.0
    np.testing.assert_allclose(half, full * 0.5, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("successful", [False, True])
def test_disabled_progression_holds_initial_difficulty_beyond_scoring_windows(
    curriculum_env: ManagerBasedEnv, successful: bool
) -> None:
    curriculum_env.curriculum_manager = CurriculumManager(
        {"terrain_prog": _terrain_curriculum_cfg(enabled=False, initial_difficulty=2.5)},
        curriculum_env,
    )
    for _ in range(30):
        logs = _episode(curriculum_env, terminated=not successful, truncated=successful)
        assert _term(curriculum_env).difficulty == 2.5
        assert logs["Curriculum/terrain_prog/episode_scored"] == 0.0
        assert logs["Curriculum/terrain_prog/window_episodes"] == 0.0
        assert logs["Curriculum/terrain_prog/promoted"] == 0.0
        assert logs["Curriculum/terrain_prog/demoted"] == 0.0
    terrain = cast(DeformableTerrain, curriculum_env.scene.terrain)
    recipe = cast(HeightfieldGeneratorCfg, terrain.cfg.heightfield).recipe
    assert recipe.modules[-1] == ("Scale", 2.5)


def test_curriculum_enabled_flag_rejects_nonboolean(curriculum_env: ManagerBasedEnv) -> None:
    with pytest.raises(ValueError, match="enabled must be a boolean"):
        TerrainDifficultyCurriculum(_terrain_curriculum_cfg(enabled="false"), curriculum_env)
