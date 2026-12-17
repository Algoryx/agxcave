"""Native coverage of authored compaction state, depth and episode resets."""

import agx
import agxTerrain
import pytest

from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg, TerrainMaterialLib
from agxcave.agxenvs.utils.cleanup import CleanupStack


def _material_signature(terrain: agxTerrain.Terrain) -> tuple[float, ...]:
    material = terrain.getTerrainMaterial()
    bulk, compression = material.getBulkProperties(), material.getCompactionProperties()
    return (
        bulk.getDensity(),
        bulk.getMaximumDensity(),
        bulk.getYoungsModulus(),
        bulk.getFrictionAngle(),
        bulk.getCohesion(),
        bulk.getSwellFactor(),
        compression.getPreconsolidationStress(),
        compression.getCompressionIndex(),
    )


@pytest.mark.parametrize(
    "material,depth,regenerate",
    [("sand_1", None, False), ("sand_1", 0.08, True), ("dirt_1", 0.08, False), ("snow", None, True)],
)
def test_initial_compaction_reaches_native_grid_and_is_restored_on_reset(
    sim_ctx: SimulationContext, material: TerrainMaterialLib, depth: float | None, regenerate: bool
) -> None:
    reference = agxTerrain.Terrain(5, 5, 0.04, 0.4)
    assert reference.loadLibraryMaterial(material)
    expected_material = _material_signature(reference)
    cfg = DeformableTerrainCfg(
        name="InitialCompactionTestTerrain",
        terrain_material=material,
        num_elements_x=5,
        num_elements_y=5,
        element_size=0.04,
        max_depth=0.4,
        initial_compaction=0.9,
        initial_compaction_depth=depth,
        regenerate_each_episode=regenerate,
    )
    with CleanupStack() as cleanup:
        terrain = DeformableTerrain(cfg)
        cleanup.callback(terrain.close)
        native = terrain.terrain
        grid = native.getTerrainGridControl()
        indices = (agx.Vec2i64(0, 0), agx.Vec2i64(2, 2), agx.Vec2i64(4, 4))
        for _ in range(3):
            assert _material_signature(native) == pytest.approx(expected_material)
            assert native.calculateTotalSolidMass() < reference.calculateTotalSolidMass()
            for index in indices:
                assert native.getHeight(index) == pytest.approx(0.0)
                assert grid.getSurfaceCompaction(index) == pytest.approx(0.9)
                deep_z = grid.findIndexFromSurfaceDepth(index, 0.2)
                assert grid.getCompaction(index, deep_z) == pytest.approx(0.9 if depth is None else 1.0)
            # Runtime compaction must remain free to evolve, not be overwritten every step.
            grid.setSurfaceCompaction(indices[1], 1.1)
            sim_ctx.step(render=False)
            assert grid.getSurfaceCompaction(indices[1]) == pytest.approx(1.1)
            native.setHeight(indices[1], -0.04)
            terrain.reset()


@pytest.mark.parametrize("material", ["sand_1", "dirt_1", "snow"])
def test_default_compaction_preserves_nominal_native_state_and_height(
    sim_ctx: SimulationContext, material: TerrainMaterialLib
) -> None:
    reference = agxTerrain.Terrain(5, 5, 0.04, 0.4)
    assert reference.loadLibraryMaterial(material)
    cfg = DeformableTerrainCfg(
        terrain_material=material, num_elements_x=5, num_elements_y=5, element_size=0.04, max_depth=0.4
    )
    with CleanupStack() as cleanup:
        terrain = DeformableTerrain(cfg)
        cleanup.callback(terrain.close)
        index = agx.Vec2i64(2, 2)
        grid = terrain.terrain.getTerrainGridControl()
        assert cfg.initial_compaction == 1.0
        assert cfg.initial_compaction_depth is None
        for _ in range(2):
            assert grid.getSurfaceCompaction(index) == pytest.approx(1.0)
            assert terrain.terrain.getHeight(index) == pytest.approx(0.0)
            assert terrain.terrain.calculateTotalSolidMass() == reference.calculateTotalSolidMass()
            assert _material_signature(terrain.terrain) == pytest.approx(_material_signature(reference))
            assert terrain.terrain.getProperties().getSoilParticleSizeScaling() == pytest.approx(
                reference.getProperties().getSoilParticleSizeScaling()
            )
            grid.setSurfaceCompaction(index, 1.1)
            terrain.reset()


@pytest.mark.parametrize("compaction", [0.0, -0.1, float("nan"), float("inf"), float("-inf")])
def test_invalid_initial_compaction_is_rejected_before_native_construction(compaction: float) -> None:
    with pytest.raises(ValueError, match="initial_compaction must be positive and finite"):
        DeformableTerrain(DeformableTerrainCfg(initial_compaction=compaction))


@pytest.mark.parametrize("depth", [0.0, -0.1, float("nan"), float("inf"), 0.41])
def test_invalid_compaction_depth_is_rejected_before_native_construction(depth: float) -> None:
    with pytest.raises(ValueError, match="initial_compaction_depth must be positive"):
        DeformableTerrain(DeformableTerrainCfg(initial_compaction_depth=depth, max_depth=0.4))


@pytest.mark.parametrize("spacing, particle_scale", [(0.08, 1.0), (0.02, 0.5)])
def test_h1_surface_profile_and_nominal_deep_soil_survive_reset(
    sim_ctx: SimulationContext, spacing: float, particle_scale: float
) -> None:
    with CleanupStack() as cleanup:
        terrain = DeformableTerrain(
            DeformableTerrainCfg(
                terrain_material="sand_1",
                num_elements_x=7,
                num_elements_y=5,
                element_size=spacing,
                max_depth=0.4,
                soil_particle_size_scaling=particle_scale,
                initial_compaction=0.85,
                initial_compaction_depth=0.10,
                regenerate_each_episode=True,
            )
        )
        cleanup.callback(terrain.close)
        native = terrain.terrain
        grid = native.getTerrainGridControl()
        index = agx.Vec2i64(3, 2)
        for _ in range(3):
            assert grid.getSurfaceCompaction(index) == pytest.approx(0.85)
            boundary = grid.findIndexFromSurfaceDepth(index, 0.10)
            assert grid.getCompaction(index, boundary) == pytest.approx(0.85)
            assert grid.getCompaction(index, boundary - 1) == pytest.approx(1.0)
            assert native.getHeight(index) == pytest.approx(0.0)
            grid.setSurfaceCompaction(index, 1.1)
            sim_ctx.step(render=False)
            assert grid.getSurfaceCompaction(index) == pytest.approx(1.1)
            terrain.reset()
