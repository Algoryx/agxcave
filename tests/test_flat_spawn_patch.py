"""Physical spawn support and deterministic, local heightfield flattening."""

from copy import deepcopy
from pathlib import Path
from typing import cast

import agx
import agxCollide
import numpy as np
import pytest
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.unitree_h1.unitree_h1 import UNITREE_H1_FOOT_BODY_NAMES
from agxcave.agxenvs.sensors import HeightScanner
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import FlatCfg, AndFlatInCenterCfg
from agxcave.agxenvs.terrains.heightfield_source import HeightfieldGenerator
from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg
from agxcave.agxtasks.locomotion.config.unitree_h1.deformable_locomotion_cfg import DeformableLocomotionEnvCfg
from agxcave.cli.play.play_sb3_impl import _apply_play_hydra_overrides, _load_play_env_cfg


@pytest.mark.parametrize("n,spacing", [(801, 0.02), (751, 0.08)], ids=["paper", "training"])
@pytest.mark.parametrize("seed", [1001, 2001])
def test_flat_patch_preserves_outer_roughness_and_random_stream(n: int, spacing: float, seed: int) -> None:
    # Explicitly warm the backend: artificial-terrains 0.20's initial registry
    # discovery consumes NumPy draws independently of the requested recipe.
    HeightfieldGenerator(HeightfieldGeneratorCfg(recipe=FlatCfg())).generate(
        resolution=(2, 2), size=(1.0, 1.0), rng=np.random.default_rng(0)
    )
    cfg = deepcopy(cast(HeightfieldGeneratorCfg, DeformableLocomotionEnvCfg().scene.terrain.heightfield))
    cfg.recipe.set_parameter("difficulty", 5.0)
    cfg.flat_patch = None
    size = (n - 1) * spacing
    kwargs = {"resolution": (n, n), "size": (size, size)}
    plain = HeightfieldGenerator(cfg).generate(**kwargs, rng=np.random.default_rng(seed))
    cfg.flat_patch = AndFlatInCenterCfg(width=0.8, transition_width=0.25, randomize_orientation=False)
    before = np.random.get_state()
    flat = HeightfieldGenerator(cfg).generate(**kwargs, rng=np.random.default_rng(seed))
    after = np.random.get_state()
    np.testing.assert_equal(before, after)

    # artificial-terrains samples with endpoint=False; native interpolation is
    # checked separately below on both actual AGX grids.
    coords = np.linspace(-size / 2, size / 2, n, endpoint=False)
    distance = np.maximum(np.abs(coords[:, None]), np.abs(coords[None, :]))
    core = distance <= 0.4
    outside = distance >= 0.65
    blend = (distance > 0.4) & (distance < 0.65)
    np.testing.assert_array_equal(flat.heights[core], 0.0)
    np.testing.assert_array_equal(flat.heights[outside], plain.heights[outside])
    assert np.any(np.abs(plain.heights[core]) > 1e-4)
    assert np.any((np.abs(flat.heights[blend]) > 1e-6) & (np.abs(flat.heights[blend] - plain.heights[blend]) > 1e-6))
    assert np.all(np.abs(flat.heights) <= np.abs(plain.heights) + 1e-12)
    assert np.isfinite(flat.heights).all()
    np.testing.assert_array_equal(flat.extent, plain.extent)
    np.testing.assert_array_equal(flat.position_xy, plain.position_xy)

    cfg.flat_patch.enabled = False
    disabled = HeightfieldGenerator(cfg).generate(**kwargs, rng=np.random.default_rng(seed))
    np.testing.assert_array_equal(disabled.heights, plain.heights)


@pytest.mark.parametrize(
    "width,transition_width",
    [(0.0, 0.25), (float("nan"), 0.25), (0.8, -0.1), (0.8, float("inf"))],
)
def test_flat_patch_rejects_invalid_dimensions_at_generation(width: float, transition_width: float) -> None:
    cfg = AndFlatInCenterCfg(width=width, transition_width=transition_width)
    with pytest.raises(ValueError, match="finite and"):
        _ = cfg.modules


@pytest.mark.parametrize("n,spacing", [(801, 0.02), (751, 0.08)], ids=["paper", "training"])
def test_saved_reference_and_hydra_controls_provide_two_supported_native_feet(n: int, spacing: float) -> None:
    checkpoint = (
        Path(__file__).resolve().parents[1]
        / "pretrained/agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0/sb3/sand_trained.zip"
    )
    task = "agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0"
    # The original snapshot intentionally has no flat_patch field. Restoring it
    # must keep this newly registered task default without changing recipe lists.
    cfg = _load_play_env_cfg(str(checkpoint), DeformableLocomotionEnvCfg(), task)
    cfg, _ = _apply_play_hydra_overrides(
        cfg,
        {},
        [
            "env.scene.terrain.heightfield.flat_patch.enabled=true",
            "env.scene.terrain.heightfield.flat_patch.width=0.8",
            "env.scene.terrain.heightfield.flat_patch.transition_width=0.25",
            "env.curriculums.terrain_prog.params.enabled=false",
            "env.curriculums.terrain_prog.params.initial_difficulty=5.0",
            "env.curriculums.terrain_prog.params.max_difficulty=5.0",
        ],
    )
    cfg.seed = 1001
    cfg.sim.headless = True
    cfg.sim.render_interval = 0
    cfg.scene.viewer = None
    cfg.scene.robot.plx_cfg.visible = False
    cfg.scene.terrain.num_elements_x = cfg.scene.terrain.num_elements_y = n
    cfg.scene.terrain.element_size = spacing
    cfg.scene.terrain.soil_particle_size_scaling = 0.5 if spacing == 0.02 else 1.0
    env = ManagerBasedEnv(cfg)
    try:
        env.command_manager.set_override("base_velocity", torch.zeros(4))
        for _ in range(2):
            env.reset()
            scanner = cast(HeightScanner, env.scene.sensors["terrain_height_scanner"])
            robot = cast(Articulation, env.scene.assets["robot"])
            for name in UNITREE_H1_FOOT_BODY_NAMES:
                body = robot.get_rigid_body(name)
                for geometry in body.getGeometries():
                    if not geometry.getEnableCollisions():
                        continue
                    geometry.updateBoundingVolume()
                    bounds = cast(agxCollide.BoundingAABB, geometry.getBoundingVolume())
                    low, high = cast(agx.Vec3, bounds.min()), cast(agx.Vec3, bounds.max())
                    for x in (low.x(), high.x()):
                        for y in (low.y(), high.y()):
                            assert scanner.get_height_from_point(np.array([x, y])) == pytest.approx(0.0, abs=1e-9)
                    assert low.z() == pytest.approx(0.005, abs=0.0002)
    finally:
        env.close()
