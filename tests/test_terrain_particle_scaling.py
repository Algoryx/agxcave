"""Native coverage of independent deformable-terrain particle sizing."""

import agxTerrain
import pytest

from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


@pytest.mark.parametrize("scaling", [0.5, 1.0, 2.0])
def test_particle_scaling_reaches_native_terrain_and_survives_reset(sim_ctx: SimulationContext, scaling: float) -> None:
    cfg = DeformableTerrainCfg(
        name="ParticleScalingTerrain",
        terrain_material="snow",
        num_elements_x=11,
        num_elements_y=11,
        element_size=0.04,
        max_depth=0.5,
    )
    # The 1.0 case deliberately exercises the omitted/default field value.
    if scaling != 1.0:
        cfg.soil_particle_size_scaling = scaling

    reference = agxTerrain.Terrain(11, 11, 0.04, 0.5)
    assert reference.loadLibraryMaterial("snow")
    with CleanupStack() as cleanup:
        terrain = DeformableTerrain(cfg)
        cleanup.callback(terrain.close)
        assert cfg.soil_particle_size_scaling == scaling
        assert terrain.terrain.getProperties().getSoilParticleSizeScaling() == pytest.approx(scaling)
        assert terrain.resolution == (11, 11)
        assert terrain.size == pytest.approx((0.4, 0.4))
        assert terrain.terrain.getElementSize() == pytest.approx(0.04)
        assert terrain.terrain.getParticleNominalRadius() == reference.getParticleNominalRadius()
        assert terrain.terrain.calculateTotalSolidMass() == reference.calculateTotalSolidMass()

        sim_ctx.step(render=False)
        terrain.reset()
        sim_ctx.step(render=False)

        assert terrain.terrain.getProperties().getSoilParticleSizeScaling() == pytest.approx(scaling)
        assert terrain.resolution == (11, 11)
        assert terrain.size == pytest.approx((0.4, 0.4))
        assert terrain.terrain.getParticleNominalRadius() == reference.getParticleNominalRadius()
        assert terrain.terrain.calculateTotalSolidMass() == reference.calculateTotalSolidMass()


@pytest.mark.parametrize("scaling", [0.0, -0.5, float("nan"), float("inf"), float("-inf")])
def test_invalid_particle_scaling_is_rejected_before_native_construction(scaling: float) -> None:
    cfg = DeformableTerrainCfg(soil_particle_size_scaling=scaling)

    # No SimulationContext is needed: invalid settings must fail before loading AGX objects.
    with pytest.raises(ValueError, match="soil_particle_size_scaling must be positive and finite"):
        DeformableTerrain(cfg)
