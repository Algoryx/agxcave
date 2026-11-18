"""Native coverage for guarded resets, cached repose restoration and fallbacks."""

from pathlib import Path
from typing import Literal

import agx
import agxTerrain
import numpy as np
import pytest

from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sensors import HeightScanner
from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg, NpzHeightfieldCfg
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain, _surface_is_stable
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import AndSetDifficulty, CombinedHeightfieldRecipeCfg


def _cfg(mode: Literal["full", "guarded_sand"] = "guarded_sand") -> DeformableTerrainCfg:
    return DeformableTerrainCfg(
        num_elements_x=21,
        num_elements_y=21,
        element_size=0.04,
        max_depth=0.5,
        terrain_material="sand_1",
        initial_compaction=0.85,
        initial_compaction_depth=0.10,
        reset_avalanche_mode=mode,
    )


def _assert_native_equal(left: DeformableTerrain, right: DeformableTerrain) -> None:
    a, b = left.terrain, right.terrain
    assert np.array_equal(
        HeightScanner._height_field_heights(a.getHeightField()), HeightScanner._height_field_heights(b.getHeightField())
    )
    assert a.calculateTotalSolidMass() == b.calculateTotalSolidMass()
    assert left.resolution == right.resolution
    nx, ny = left.resolution
    for x in range(nx):
        for y in range(ny):
            index = agx.Vec2i64(x, y)
            assert a.getTanReposeAngle(index) == b.getTanReposeAngle(index)
    for x, y in ((2, 2), (nx // 2, ny // 2), (nx - 3, ny - 3)):
        index = agx.Vec2i64(x, y)
        for depth in (0.0, 0.05, 0.10, 0.2):
            ga, gb = a.getTerrainGridControl(), b.getTerrainGridControl()
            assert ga.getCompaction(index, ga.findIndexFromSurfaceDepth(index, depth)) == gb.getCompaction(
                index, gb.findIndexFromSurfaceDepth(index, depth)
            )


def test_mode_defaults_and_serialization():
    assert DeformableTerrainCfg().reset_avalanche_mode == "full"
    cfg = _cfg()
    restored = _cfg("full")
    restored.from_dict(cfg.to_dict())
    assert restored.reset_avalanche_mode == "guarded_sand"
    with pytest.raises(ValueError, match="reset_avalanche_mode"):
        cfg.from_dict({"reset_avalanche_mode": "invalid"})
        cfg.validate()


def test_stability_checks_diagonals_and_nonfinite_values():
    assert _surface_is_stable(np.array([[0.0, 0.5], [0.5, 1.0]]), 1.0, 1.0)
    assert not _surface_is_stable(np.array([[0.0, 0.7], [0.7, 1.4]]), 1.0, 1.0)
    assert not _surface_is_stable(np.array([[0.0, -0.7], [0.7, 0.0]]), 1.0, 1.0)
    for value in (float("nan"), float("inf"), float("-inf")):
        assert not _surface_is_stable(np.array([[0.0, value], [0.0, 0.0]]), 1.0, 1.0)
        assert not _surface_is_stable(np.zeros((2, 2)), 1.0, value)
    assert not _surface_is_stable(np.zeros((1, 2)), 1.0, 1.0)


@pytest.mark.parametrize("locked_borders", [False, True])
def test_stale_hardened_threshold_is_restored_and_hot_reset_queues_nothing(
    sim_ctx: SimulationContext, locked_borders: bool
):
    full, guarded = DeformableTerrain(_cfg("full")), DeformableTerrain(_cfg())
    center = agx.Vec2i64(10, 10)
    try:
        for terrain in (full, guarded):
            terrain.terrain.getProperties().setEnableLockedBorders(locked_borders)
            terrain.reset()
        sim_ctx.step(render=False)
        _assert_native_equal(full, guarded)
        for terrain in (full, guarded):
            terrain.terrain.getTerrainGridControl().setSurfaceCompactionToDepth(center, 1.2, 0.1)
            terrain.terrain.triggerForceAvalancheAll()
        sim_ctx.step(render=False)
        hardened = guarded.terrain.getTanReposeAngle(center)
        for terrain in (full, guarded):
            terrain.reset()
        assert guarded.last_reset_avalanche is not None
        assert guarded.last_reset_avalanche.mode == "guarded_sand"
        assert guarded.last_reset_avalanche.queued_columns == 1
        sim_ctx.step(render=False)
        assert guarded.terrain.getTanReposeAngle(center) < hardened
        _assert_native_equal(full, guarded)
        for terrain in (full, guarded):
            terrain.reset()
        assert guarded.last_reset_avalanche.queued_columns == 0
        sim_ctx.step(render=False)
        _assert_native_equal(full, guarded)
        assert guarded.terrain.getProperties().getEnableAvalanching()
    finally:
        full.close()
        guarded.close()


def test_steep_reset_uses_full_scan_and_matches_native_relaxation(sim_ctx: SimulationContext, tmp_path: Path):
    heights = np.zeros((21, 21))
    heights[8:13, 8:13] = 0.3
    filename = tmp_path / "cliff.npz"
    np.savez(filename, heights=heights, extent=np.array([-0.4, 0.4, -0.4, 0.4]))
    cfg = _cfg()
    cfg.heightfield = NpzHeightfieldCfg(filename=str(filename))
    full_cfg = cfg.copy()
    full_cfg.reset_avalanche_mode = "full"
    full, guarded = DeformableTerrain(full_cfg), DeformableTerrain(cfg)
    try:
        full.reset()
        guarded.reset()
        assert guarded.last_reset_avalanche is not None
        assert guarded.last_reset_avalanche.reason == "unstable_surface"
        for _ in range(30):
            sim_ctx.step(render=False)
        _assert_native_equal(full, guarded)
        assert np.max(np.abs(heights - HeightScanner._height_field_heights(full.height_field))) > 0.01
    finally:
        full.close()
        guarded.close()


@pytest.mark.parametrize(
    "unsupported", ["profile", "depth", "material", "swell", "rate", "mixed", "authored", "disabled", "angle"]
)
def test_unsupported_state_retains_full_scan(sim_ctx: SimulationContext, unsupported: str):
    cfg = _cfg()
    if unsupported == "profile":
        cfg.initial_compaction = 1.05
    elif unsupported == "depth":
        cfg.initial_compaction_depth = 0.08
    elif unsupported == "material":
        cfg.terrain_material = "dirt_1"
    terrain = DeformableTerrain(cfg)
    try:
        native = terrain.terrain
        if unsupported == "swell":
            native.getTerrainMaterial().getBulkProperties().setSwellFactor(1.2)
        elif unsupported == "rate":
            native.getTerrainMaterial().getCompactionProperties().setAngleOfReposeCompactionRate(-1.0)
        elif unsupported == "mixed":
            other = agxTerrain.TerrainMaterial()
            assert agxTerrain.TerrainMaterialLibrary.loadMaterialProfile("dirt_1", other)
            native.addTerrainMaterial(other)
            assert native.hasMultipleTerrainMaterials()
        elif unsupported == "disabled":
            native.getProperties().setEnableAvalanching(False)
        elif unsupported == "angle":
            bulk = native.getTerrainMaterial().getBulkProperties()
            bulk.setFrictionAngle(0.0)
            bulk.setDeltaReposeAngle(0.0)
        elif unsupported == "authored":
            native.getTerrainDataAtlas().setAuthoredSlopeData(
                agx.Vec2i64(10, 10), agxTerrain.AuthoredSlopeData(0.1, 0.1, 1.0)
            )
        terrain.reset()
        decision = terrain.last_reset_avalanche
        assert decision is not None and decision.mode == "full"
        assert decision.reason == (
            "unsupported_profile"
            if unsupported in ("profile", "depth", "material")
            else "authored_slopes"
            if unsupported == "authored"
            else "unsupported_material"
        )
        if unsupported == "disabled":
            assert not native.getProperties().getEnableAvalanching()
    finally:
        terrain.close()


@pytest.mark.parametrize("spacing, particle_scale, regenerate", [(0.08, 1.0, False), (0.02, 0.5, True)])
def test_rough_h1_resets_match_full_scan_after_hardening(
    sim_ctx: SimulationContext, spacing: float, particle_scale: float, regenerate: bool
):
    cfg = _cfg()
    cfg.num_elements_x = 31  # Include a rectangular native grid.
    cfg.element_size = spacing
    cfg.soil_particle_size_scaling = particle_scale
    cfg.regenerate_each_episode = regenerate
    cfg.seed = 123
    # Keep the measured H1 noise recipe local so this framework regression does
    # not depend on the separate deformable-locomotion task or its spawn patch.
    cfg.heightfield = HeightfieldGeneratorCfg(
        recipe=CombinedHeightfieldRecipeCfg(
            children=[
                [
                    (
                        "Octaves",
                        {
                            "num_octaves": 3,
                            "start": 2.0,
                            "persistence": 0.6,
                            "amplitude_start": 0.03,
                            "random_amp": 0.0,
                            "random_sign": False,
                        },
                    ),
                    ("WeightedSum", {}),
                ],
                AndSetDifficulty(difficulty=5.0),
            ]
        )
    )
    full_cfg = cfg.copy()
    full_cfg.reset_avalanche_mode = "full"
    full, guarded = DeformableTerrain(full_cfg), DeformableTerrain(cfg)
    previous = None
    center = agx.Vec2i64(15, 10)
    try:
        for _ in range(3):
            full.reset()
            guarded.reset()
            decision = guarded.last_reset_avalanche
            assert decision is not None and decision.mode == "guarded_sand"
            assert decision.reason == "stable_surface"
            assert guarded.terrain.getProperties().getEnableAvalanching()
            current = HeightScanner._height_field_heights(guarded.height_field)
            assert np.ptp(current) > 0.0
            if previous is not None:
                assert np.array_equal(current, previous) != regenerate
            previous = current
            for _ in range(3):
                sim_ctx.step(render=False)
            _assert_native_equal(full, guarded)
            # Deliberately leave a hardened cache for the next episode's reset.
            for terrain in (full, guarded):
                native = terrain.terrain
                native.getTerrainGridControl().setSurfaceCompactionToDepth(center, 1.2, 0.1)
                native.triggerForceAvalancheAll()
            sim_ctx.step(render=False)
    finally:
        full.close()
        guarded.close()
