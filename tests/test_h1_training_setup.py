"""Native coverage for H1 adaptation ranges, reset placement and worker seeds."""

import json
from collections.abc import Sequence
from typing import cast

import agx
import agxCollide
from gymnasium.spaces import Box
import numpy as np
import pytest
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.unitree_h1.unitree_h1 import UNITREE_H1_FOOT_BODY_NAMES, UNITREE_H1_JOINT_NAMES
from agxcave.agxenvs.managers.curriculum_manager import CurriculumManager
from agxcave.agxenvs.managers.reward_manager import RewardManager
from agxcave.agxenvs.sensors import HeightScanner
from agxcave.agxenvs.terrains import HeightfieldGeneratorCfg
from agxcave.agxenvs.terrains.heightfield_source import HeightfieldData, HeightfieldGenerator
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxrl.sb3.envs import create_sb3_env
from agxcave.agxtasks.locomotion.config.unitree_h1.deformable_locomotion_cfg import DeformableLocomotionEnvCfg
from agxcave.agxtasks.locomotion.mdp.commands.velocity_command import UniformVelocityCommand
from agxcave.agxtasks.locomotion.mdp.curriculums import WalkingCurriculum
from agxcave.agxtasks.locomotion.mdp.events import reset_h1_on_terrain


def _small_cfg() -> DeformableLocomotionEnvCfg:
    cfg = DeformableLocomotionEnvCfg()
    cfg.sim.headless = True
    cfg.sim.render_interval = 0
    cfg.scene.robot.plx_cfg.visible = False
    cfg.scene.terrain.num_elements_x = cfg.scene.terrain.num_elements_y = 41
    cfg.scene.terrain.element_size = 0.05
    cfg.scene.terrain.max_depth = 0.3
    return cfg


@pytest.mark.parametrize("ground_z", [0.0, 0.2, -0.1])
@pytest.mark.parametrize("relaxation", [False, True])
def test_reset_places_collision_feet_above_regenerated_height_and_keeps_nominal_joints(
    monkeypatch: pytest.MonkeyPatch, ground_z: float, relaxation: bool
) -> None:
    def generate(
        source: HeightfieldGenerator,
        *,
        resolution: tuple[int, int],
        size: tuple[float, float],
        rng: np.random.Generator,
    ) -> HeightfieldData:
        sx, sy = size
        return HeightfieldData(np.full(resolution, ground_z), np.zeros(2), np.array([-sx / 2, sx / 2, -sy / 2, sy / 2]))

    monkeypatch.setattr(HeightfieldGenerator, "generate", generate)
    cfg = _small_cfg()
    cfg.seed = 123
    cfg.scene.reset_relaxation.enabled = relaxation
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg)
        cleanup.callback(env.close)
        robot = cast(Articulation, env.scene.assets["robot"])
        joints_before = robot.joint_interface.positions(UNITREE_H1_JOINT_NAMES)
        env.reset()
        bottom_heights: list[float] = []
        for name in UNITREE_H1_FOOT_BODY_NAMES:
            for geometry in cast(Sequence[agxCollide.Geometry], robot.get_rigid_body(name).getGeometries()):
                geometry.updateBoundingVolume()
                bound = cast(agxCollide.BoundingAABB, geometry.getBoundingVolume())
                bottom_heights.append(cast(agx.Vec3, bound.min()).z())
        if relaxation:
            # The real post-placement physics steps allow the robot to fall a
            # little under gravity; the feet must still be above the surface.
            assert env.extras["log"]["ResetRelaxation/steps"] > 0
            assert ground_z < min(bottom_heights) <= ground_z + 0.005 + 1e-6
        else:
            assert min(bottom_heights) == pytest.approx(ground_z + 0.005, abs=1e-6)
        assert robot.joint_interface.positions(UNITREE_H1_JOINT_NAMES) == pytest.approx(joints_before, abs=1e-6)
        position = cast(agx.Vec3, robot.assembly.getPosition())
        first_root = (position.x(), position.y(), position.z())
        env.reset()
        position = cast(agx.Vec3, robot.assembly.getPosition())
        assert (position.x(), position.y(), position.z()) == pytest.approx(first_root)
        action = np.zeros(cast(Box, env.action_space).shape, dtype=np.float32)
        observation, reward, _, _, _ = env.step(action)
        assert torch.isfinite(cast(dict[str, torch.Tensor], observation)["policy"]).all()
        assert np.isfinite(reward)


def test_rough_spawn_checks_both_foot_bounds_without_changing_terrain(monkeypatch: pytest.MonkeyPatch) -> None:
    def generate(
        source: HeightfieldGenerator,
        *,
        resolution: tuple[int, int],
        size: tuple[float, float],
        rng: np.random.Generator,
    ) -> HeightfieldData:
        sx, sy = size
        xs = np.linspace(-sx / 2, sx / 2, resolution[0])[:, None]
        ys = np.linspace(-sy / 2, sy / 2, resolution[1])[None, :]
        return HeightfieldData(0.12 + 0.15 * xs - 0.1 * ys, np.zeros(2), np.array([-sx / 2, sx / 2, -sy / 2, sy / 2]))

    monkeypatch.setattr(HeightfieldGenerator, "generate", generate)
    cfg = _small_cfg()
    # Isolate the geometric event from later gravity/settling; the parameterized
    # flat/elevated-ground test above covers the complete relaxation path too.
    cfg.scene.reset_relaxation.enabled = False
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg)
        cleanup.callback(env.close)
        env.reset()
        scanner = cast(HeightScanner, env.scene.sensors["terrain_height_scanner"])
        robot = cast(Articulation, env.scene.assets["robot"])
        terrain = cast(DeformableTerrain, env.scene.terrain)
        heights_before = HeightScanner._height_field_heights(terrain.height_field)
        for name in UNITREE_H1_FOOT_BODY_NAMES:
            for geometry in cast(Sequence[agxCollide.Geometry], robot.get_rigid_body(name).getGeometries()):
                geometry.updateBoundingVolume()
                bound = cast(agxCollide.BoundingAABB, geometry.getBoundingVolume())
                low, high = cast(agx.Vec3, bound.min()), cast(agx.Vec3, bound.max())
                for x in (low.x(), high.x()):
                    for y in (low.y(), high.y()):
                        assert low.z() >= scanner.get_height_from_point(np.array([x, y])) + 0.005 - 1e-6
        reset_h1_on_terrain(
            env,
            cfg.events.place_on_terrain.params["robot_cfg"],
            cfg.events.place_on_terrain.params["height_scanner_cfg"],
        )
        np.testing.assert_array_equal(HeightScanner._height_field_heights(terrain.height_field), heights_before)


def test_final_stage_velocity_ranges_and_gait_remain_fixed_after_a_qualifying_episode() -> None:
    cfg = _small_cfg()
    command_cfg = cfg.commands.base_velocity
    assert not command_cfg.curriculum
    assert command_cfg.ranges.lin_vel_x == (-1.0, 2.0)
    assert command_cfg.ranges.lin_vel_y == (-0.5, 0.5)
    assert command_cfg.ranges.ang_vel_z == (-1.0, 1.0)
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg)
        cleanup.callback(env.close)
        env.reset(seed=123)
        command = cast(UniformVelocityCommand, env.command_manager.get_term("base_velocity"))
        manager = cast(CurriculumManager, env.curriculum_manager)
        gait = cast(WalkingCurriculum, manager.get_term("vel_prog"))
        cycle_before = gait.cycle_time
        assert cycle_before == 0.54872
        env.extras.update(episode_length=2000, truncated=True, terminated=False)
        env.total_step_count = 2000
        rewards = cast(RewardManager, env.reward_manager)
        rewards._episode_sums["tracking_lin_vel_x"] = (
            rewards.get_term_cfg("tracking_lin_vel_x").weight * 2000 * env.step_dt
        )
        gait(env)
        assert command.cfg.ranges.lin_vel_x == (-1.0, 2.0)
        assert command.cfg.ranges.lin_vel_y == (-0.5, 0.5)
        assert command.cfg.ranges.ang_vel_z == (-1.0, 1.0)
        assert gait.cycle_time == cycle_before
        env.reset()
        assert gait.cycle_time == cycle_before
        for _ in range(30):
            command.reset()
            assert -1.0 <= command.command[0] <= 2.0
            assert -0.5 <= command.command[1] <= 0.5
            assert -1.0 <= command.command[2] <= 1.0


@pytest.mark.parametrize(
    "master_seed,configured_seed,terrain_seed",
    [(None, 456, None), (123, 456, None), (123, 456, 789), (123, None, 789)],
)
def test_worker_construction_seeds_terrain_reproducibly_and_does_not_mutate_input_cfg(
    master_seed: int | None, configured_seed: int | None, terrain_seed: int | None
) -> None:
    cfg = _small_cfg()
    cfg.seed = configured_seed
    cfg.scene.terrain.seed = terrain_seed
    cfg.curriculums.terrain_prog.params["initial_difficulty"] = 1.0
    source_cfg = cast(HeightfieldGeneratorCfg, cfg.scene.terrain.heightfield)
    source_cfg.recipe.set_parameter("difficulty", 1.0)
    before = json.dumps(cfg.to_dict(), default=str, sort_keys=True)
    snapshots: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for rank in (0, 1, 0):
        factory = create_sb3_env(rank, "agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0", cfg, seed=master_seed)
        with CleanupStack() as cleanup:
            wrapped = factory()
            cleanup.callback(wrapped.close)
            native = cast(ManagerBasedEnv, wrapped.unwrapped)
            terrain = cast(DeformableTerrain, native.scene.terrain)
            command = native.command_manager.get_term("base_velocity")
            heights = [HeightScanner._height_field_heights(terrain.height_field)]
            commands = []
            first_reset_seed = master_seed + rank if master_seed is not None else None
            expected_reset_seed = first_reset_seed if first_reset_seed is not None else configured_seed
            for reset_seed in (first_reset_seed, None):
                wrapped.reset(seed=reset_seed)
                assert native.np_random_seed == expected_reset_seed
                heights.append(HeightScanner._height_field_heights(terrain.height_field))
                commands.append(command.command.detach().cpu().numpy().copy())
            action_sample = cast(Box, wrapped.action_space).sample()
            snapshots.append((np.stack(heights), np.stack(commands), action_sample))
            assert native.cfg is not cfg
            assert native.cfg.seed == configured_seed
            # Mutating a worker's nested settings must not affect the source or
            # the next factory, even when factories run in the same process.
            worker_cfg = cast(DeformableLocomotionEnvCfg, native.cfg)
            worker_cfg.commands.base_velocity.ranges.lin_vel_x = (9.0, 10.0)
            worker_cfg.curriculums.terrain_prog.params["initial_difficulty"] = 4.0
        assert json.dumps(cfg.to_dict(), default=str, sort_keys=True) == before
    first, other, repeat = snapshots
    for original, repeated in zip(first, repeat, strict=True):
        np.testing.assert_array_equal(original, repeated)
    # The terrain keeps the seed chosen during construction across resets.
    np.testing.assert_array_equal(first[0], other[0])
    if master_seed is not None:
        assert not np.array_equal(first[1], other[1])
        assert not np.array_equal(first[2], other[2])
    else:
        np.testing.assert_array_equal(first[1], other[1])
        np.testing.assert_array_equal(first[2], other[2])
    # Repeatability is a stream, not the same terrain at every episode.
    assert not np.array_equal(first[0][0], first[0][1])
    assert cfg.seed == configured_seed
    assert cfg.scene.terrain.seed == terrain_seed
