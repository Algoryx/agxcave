"""Forced reset scans and native avalanche readiness in shared relaxation."""

from pathlib import Path
from typing import cast
from unittest.mock import Mock

import agx
import agxTerrain
import numpy as np
import pytest

from agxcave.agxenvs.assets import BoxRigidBodyCfg
from agxcave.agxenvs.relaxation_cfg import RelaxationCfg, ResetRelaxationCfg
from agxcave.agxenvs.scene import InteractiveScene, InteractiveSceneCfg
from agxcave.agxenvs.sensors import HeightScanner
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.terrains.heightfield_source_cfg import NpzHeightfieldCfg
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg, TerrainRelaxationCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.configclass import configclass

requires_avalanche_api = pytest.mark.skipif(
    not all(hasattr(agxTerrain.Terrain, name) for name in ("isAvalanching", "hasQueuedAvalancheVertices")),
    reason="Requires native AGX terrain avalanche activity/queue APIs from AGX MR 4873.",
)


def _cfg(*, relaxation: bool = False) -> DeformableTerrainCfg:
    return DeformableTerrainCfg(
        num_elements_x=21,
        num_elements_y=21,
        element_size=0.04,
        max_depth=0.5,
        terrain_material="sand_1",
        initial_compaction=0.85,
        initial_compaction_depth=0.10,
        relaxation=TerrainRelaxationCfg(enabled=relaxation),
    )


def _scene(cfg: DeformableTerrainCfg, sim_ctx: SimulationContext, relaxation: ResetRelaxationCfg) -> InteractiveScene:
    @configclass
    class SceneCfg(InteractiveSceneCfg):
        ground: DeformableTerrainCfg = cfg
        viewer = None

    scene_cfg = SceneCfg()
    scene_cfg.reset_relaxation = relaxation
    return InteractiveScene(scene_cfg, sim_ctx)


@pytest.mark.parametrize("avalanching,queued", [(False, False), (False, True), (True, False), (True, True)])
def test_readiness_distinguishes_last_step_activity_from_queued_work(avalanching: bool, queued: bool) -> None:
    # This explicit native API contract mock runs on the old installed build.
    # Physical integration cases below require the real new methods instead.
    native = Mock(spec_set=["isAvalanching", "hasQueuedAvalancheVertices"])
    native.isAvalanching.return_value = avalanching
    native.hasQueuedAvalancheVertices.return_value = queued
    terrain = DeformableTerrain.__new__(DeformableTerrain)
    terrain.cfg = _cfg(relaxation=True)
    terrain.terrain = cast(agxTerrain.Terrain, native)

    status = terrain.reset_relaxation_status()

    assert status.relaxed is (not avalanching and not queued)
    assert status.reason == ("avalanching" if avalanching else ("avalanche_work_pending" if queued else None))
    assert status.metrics == {"avalanching": float(avalanching), "queued_avalanche_vertices": float(queued)}


@pytest.mark.parametrize("locked_borders", [False, True])
def test_reset_forces_native_scan_restores_compaction_and_clears_particles(
    sim_ctx: SimulationContext, locked_borders: bool
) -> None:
    with CleanupStack() as cleanup:
        terrain = DeformableTerrain(_cfg())
        cleanup.callback(terrain.close)
        native = terrain.terrain
        native.getProperties().setEnableLockedBorders(locked_borders)
        center = agx.Vec2i64(10, 10)
        terrain.reset()
        sim_ctx.step(render=False)
        baseline = native.getTanReposeAngle(center)
        native.getTerrainGridControl().setSurfaceCompactionToDepth(center, 1.2, 0.1)
        native.triggerForceAvalancheAll()
        sim_ctx.step(render=False)
        assert native.getTanReposeAngle(center) > baseline
        particle = native.getSoilSimulationInterface().getGranularBodySystem().createParticle()
        particle.setPosition(agx.Vec3(0, 0, 10))

        terrain.reset()
        sim_ctx.step(render=False)

        assert native.getNumSoilParticles() == 0
        assert native.getTanReposeAngle(center) == baseline
        assert native.getTerrainGridControl().getSurfaceCompaction(center) == pytest.approx(0.85)
        assert native.getProperties().getEnableAvalanching()


def test_reset_forces_processing_of_an_unstable_surface(sim_ctx: SimulationContext, tmp_path: Path) -> None:
    heights = np.zeros((21, 21))
    heights[8:13, 8:13] = 0.3
    path = tmp_path / "cliff.npz"
    np.savez(path, heights=heights, extent=np.array([-0.4, 0.4, -0.4, 0.4]))
    cfg = _cfg()
    cfg.heightfield = NpzHeightfieldCfg(filename=str(path))
    with CleanupStack() as cleanup:
        terrain = DeformableTerrain(cfg)
        cleanup.callback(terrain.close)
        for _ in range(2):
            terrain.reset()
            for _ in range(30):
                sim_ctx.step(render=False)
            assert np.max(np.abs(heights - HeightScanner._height_field_heights(terrain.height_field))) > 0.01


def test_disabled_terrain_participation_preserves_existing_lifecycle(sim_ctx: SimulationContext) -> None:
    assert not DeformableTerrainCfg().relaxation.enabled
    cfg = _cfg()
    restored = _cfg(relaxation=True)
    restored.from_dict(cfg.to_dict())
    assert not restored.relaxation.enabled
    with CleanupStack() as cleanup:
        scene = _scene(cfg, sim_ctx, ResetRelaxationCfg())
        cleanup.callback(scene.close)
        scene.reset()
        assert scene.post_reset_relaxation().reason == "no_participants"
        cast(DeformableTerrain, scene.terrain).cfg.relaxation.enabled = True
        scene.cfg.reset_relaxation.enabled = False
        assert scene.post_reset_relaxation().reason == "disabled"


@requires_avalanche_api
def test_native_pending_scan_is_not_ready_but_stable_scan_finishes_in_two_steps(sim_ctx: SimulationContext) -> None:
    with CleanupStack() as cleanup:
        scene = _scene(_cfg(relaxation=True), sim_ctx, ResetRelaxationCfg())
        cleanup.callback(scene.close)
        terrain = cast(DeformableTerrain, scene.terrain)
        scene.reset()
        assert terrain.terrain.hasQueuedAvalancheVertices()
        assert not terrain.terrain.isAvalanching()
        assert terrain.reset_relaxation_status().reason == "avalanche_work_pending"

        result = scene.post_reset_relaxation()

        assert result.stable and result.steps == 2
        assert result.statuses[0].name == "ground"
        assert result.statuses[0].metrics == {"avalanching": 0.0, "queued_avalanche_vertices": 0.0}


@requires_avalanche_api
@pytest.mark.parametrize("required,fail_on_unstable", [(True, False), (True, True), (False, True)])
def test_pending_disabled_avalanche_uses_shared_failure_and_optional_policy(
    sim_ctx: SimulationContext, required: bool, fail_on_unstable: bool
) -> None:
    cfg = _cfg(relaxation=True)
    cfg.relaxation.required = required
    with CleanupStack() as cleanup:
        scene = _scene(cfg, sim_ctx, ResetRelaxationCfg(max_steps=1, stable_steps=1, fail_on_unstable=fail_on_unstable))
        cleanup.callback(scene.close)
        terrain = cast(DeformableTerrain, scene.terrain)
        terrain.terrain.getProperties().setEnableAvalanching(False)
        scene.reset()
        if required and fail_on_unstable:
            with pytest.raises(RuntimeError, match="avalanche_work_pending"):
                scene.post_reset_relaxation()
        else:
            result = scene.post_reset_relaxation()
            assert result.stable is not required
            assert result.statuses[0].reason == "avalanche_work_pending"
            assert result.statuses[0].metrics == {"avalanching": 0.0, "queued_avalanche_vertices": 1.0}


@requires_avalanche_api
def test_optional_ground_does_not_hide_required_asset_failure(sim_ctx: SimulationContext) -> None:
    ground_cfg = _cfg(relaxation=True)
    ground_cfg.relaxation.required = False

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        terrain = BoxRigidBodyCfg(
            init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(0.0, 0.0, 2.0), lin_vel=(1.0, 0.0, 0.0)),
            relaxation=RelaxationCfg(),
        )
        ground: DeformableTerrainCfg = ground_cfg
        reset_relaxation = ResetRelaxationCfg(max_steps=1, stable_steps=1)

    with CleanupStack() as cleanup:
        scene = InteractiveScene(SceneCfg(), sim_ctx)
        cleanup.callback(scene.close)
        scene.reset()
        with pytest.raises(RuntimeError, match=r"Required participants=1, failing=1.*terrain:.*velocity thresholds"):
            scene.post_reset_relaxation()


@requires_avalanche_api
def test_free_particle_motion_is_not_an_avalanche_readiness_requirement(sim_ctx: SimulationContext) -> None:
    with CleanupStack() as cleanup:
        terrain = DeformableTerrain(_cfg(relaxation=True))
        cleanup.callback(terrain.close)
        granular = terrain.terrain.getSoilSimulationInterface().getGranularBodySystem()
        cleanup.callback(granular.clearAllParticles)
        terrain.reset()
        for _ in range(2):
            sim_ctx.step(render=False)
        particle = granular.createParticle()
        particle.setPosition(agx.Vec3(0, 0, 10))
        particle.setVelocity(agx.Vec3(1, 0, 0))
        sim_ctx.step(render=False)
        assert terrain.reset_relaxation_status().relaxed
