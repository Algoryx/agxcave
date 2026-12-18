from pathlib import Path
import zipfile

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import agxcave.agxenvs.terrains.terrain_model as terrain_model_module
from agxcave.agxenvs.sensors import HeightScanner
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import (
    CombinedHeightfieldRecipeCfg,
    FlatCfg,
    GaussianHillCfg,
    HeightfieldRecipeCfg,
    LoadOrGenerateAndSetSlopeCfg,
)
from agxcave.agxenvs.terrains.heightfield_source import HeightfieldGenerator
from agxcave.agxenvs.terrains.heightfield_source_cfg import (
    HeightfieldGeneratorCfg,
    NpzHeightfieldCfg,
)
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain, ParticleMaterialMode, ParticleUpsamplingMode
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


def test_terrain_cache_generates_then_loads_in_isolated_directory(tmp_path):
    cache_dir = tmp_path / "terrain"
    recipe = LoadOrGenerateAndSetSlopeCfg(folder=str(cache_dir))
    source = HeightfieldGenerator(HeightfieldGeneratorCfg(recipe=recipe))

    assert not cache_dir.exists()
    assert ("Save", str(cache_dir)) in recipe.modules

    generated = source.generate(resolution=(17, 17), size=(8.0, 8.0), rng=np.random.default_rng(42))

    assert cache_dir.is_dir()
    assert any(cache_dir.iterdir())
    assert ("Load", str(cache_dir)) in recipe.modules
    assert ("Save", str(cache_dir)) not in recipe.modules

    loaded = source.generate(resolution=(17, 17), size=(8.0, 8.0), rng=np.random.default_rng(42))

    assert generated.heights.shape == loaded.heights.shape == (17, 17)
    assert np.isfinite(generated.heights).all()
    assert np.isfinite(loaded.heights).all()


def test_heightfield_generator_uses_repeatable_seed_sequence(monkeypatch):
    module_sequences: list[list[tuple[str, object]]] = []
    terrain = SimpleNamespace(
        array=np.zeros((2, 2)),
        extent=np.array([0.0, 1.0, 0.0, 1.0]),
        position=np.zeros(2),
    )

    monkeypatch.setattr(
        "agxcave.agxenvs.terrains.heightfield_source.at.run",
        lambda modules: module_sequences.append(list(modules)),
    )
    monkeypatch.setattr(
        "agxcave.agxenvs.terrains.heightfield_source.at.get_terrain",
        lambda: terrain,
    )

    source = HeightfieldGenerator(HeightfieldGeneratorCfg(recipe=FlatCfg()))

    def generate_seed_sequence(seed: int) -> list[int]:
        start = len(module_sequences)
        rng = np.random.default_rng(seed)
        for _ in range(2):
            source.generate(resolution=(2, 2), size=(1.0, 1.0), rng=rng)

        seeds = []
        for modules in module_sequences[start:]:
            generated_seed = modules[0][1]
            assert isinstance(generated_seed, int)
            seeds.append(generated_seed)
        return seeds

    first_sequence = generate_seed_sequence(42)
    second_sequence = generate_seed_sequence(42)

    assert first_sequence == second_sequence
    assert first_sequence[0] != first_sequence[1]
    assert module_sequences[0][1:] == [
        ("Size", [1.0, 1.0]),
        ("GridSize", [2, 2]),
        ("Plane", {}),
    ]


@pytest.mark.parametrize(
    "recipe",
    [
        pytest.param(GaussianHillCfg(position=(0.0, 0.0)), id="gaussian"),
        pytest.param(
            CombinedHeightfieldRecipeCfg(
                children=[
                    [
                        (
                            "Octaves",
                            {
                                "num_octaves": 3,
                                "start": 2.0,
                                "amplitude_start": 0.03,
                                "random_amp": 0.0,
                                "random_sign": False,
                            },
                        ),
                        ("WeightedSum", {}),
                    ]
                ]
            ),
            id="simplex-noise",
        ),
    ],
)
def test_real_heightfield_recipes_are_finite_and_repeatable(recipe: HeightfieldRecipeCfg):
    source = HeightfieldGenerator(HeightfieldGeneratorCfg(recipe=recipe))

    first = source.generate(resolution=(33, 25), size=(8.0, 6.0), rng=np.random.default_rng(42))
    first_heights = first.heights.copy()
    second = source.generate(resolution=(33, 25), size=(8.0, 6.0), rng=np.random.default_rng(42))

    assert first_heights.shape == (33, 25)
    assert np.isfinite(first_heights).all()
    assert np.ptp(first_heights) > 0.0
    np.testing.assert_array_equal(first_heights, second.heights)
    np.testing.assert_allclose(first.extent, [-4.0, 4.0, -3.0, 3.0])
    np.testing.assert_array_equal(first.position_xy, [0.0, 0.0])


def test_heightfield_source_cfg_constructs_configured_source():
    generator_cfg = HeightfieldGeneratorCfg(recipe=FlatCfg())
    npz_cfg = NpzHeightfieldCfg(filename="terrain.npz")

    generator = generator_cfg.class_type(generator_cfg)
    npz_source = npz_cfg.class_type(npz_cfg)

    assert generator.cfg is generator_cfg
    assert npz_source.cfg is npz_cfg


def test_deformable_terrain_cfg_uses_calibrated_visual_material_by_default():
    cfg = DeformableTerrainCfg()

    assert cfg.visual_roughness == 1.0
    assert cfg.shader_diffuse_color == (1.0, 1.0, 1.0)
    assert cfg.particle_material_mode is ParticleMaterialMode.INHERIT_TERRAIN
    assert cfg.particle_upsampling_mode is ParticleUpsamplingMode.DISABLED


def test_default_terrain_material_is_bundled_with_terrain():
    material = DeformableTerrainCfg().visual_material
    assert material is not None, "Default terrain must configure a bundled visual material"
    path = Path(material)
    assert path.is_absolute()
    assert path.parent == Path(terrain_model_module.__file__).parent / "textures"
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        assert any("diff" in name for name in archive.namelist())
        assert any("nor_gl" in name for name in archive.namelist())


@pytest.mark.parametrize("particle_material_mode", list(ParticleMaterialMode))
@pytest.mark.parametrize("upsampling_mode", list(ParticleUpsamplingMode))
def test_deformable_terrain_applies_visual_material_to_renderer(monkeypatch, particle_material_mode, upsampling_mode):
    calls: list[tuple] = []
    renderer = object()
    surface = object()
    monkeypatch.setattr(terrain_model_module.agxRender, "createTerrainRenderer", lambda terrain: renderer)
    monkeypatch.setattr(terrain_model_module.agxRender, "getTerrainSurfaceMesh", lambda handle: surface)
    monkeypatch.setattr(
        terrain_model_module.agxRender,
        "setRoughness",
        lambda handle, roughness: calls.append(("roughness", handle, roughness)),
    )
    monkeypatch.setattr(
        terrain_model_module.agxRender,
        "setBaseColor",
        lambda handle, color: calls.append(("color", handle, (color.x(), color.y(), color.z(), color.w()))),
    )
    monkeypatch.setattr(
        terrain_model_module.agxRender,
        "setTerrainCompactionVisualization",
        lambda handle, options: calls.append(("compaction", handle, options.enabled)),
    )
    monkeypatch.setattr(
        terrain_model_module.agxRender,
        "setTerrainHeightVisualization",
        lambda handle, options: calls.append(("heights", handle, options.enabled)),
    )
    monkeypatch.setattr(
        terrain_model_module.agxRender,
        "setTerrainParticleMaterialMode",
        lambda handle, mode: calls.append(("particle_material", handle, mode)) or True,
    )

    terrain: Any = object.__new__(DeformableTerrain)
    terrain.terrain = object()
    terrain.sim = SimpleNamespace(add=lambda _: None)
    terrain.cfg = DeformableTerrainCfg(
        visual_material=None,
        visual_roughness=0.9,
        shader_diffuse_color=(1.1, 1.2, 1.3),
        render_compaction=True,
        render_heights=False,
        particle_material_mode=particle_material_mode,
        particle_upsampling_mode=upsampling_mode,
        particle_upsampling_factor=8,
    )

    monkeypatch.setattr(
        terrain_model_module.agxRender,
        "setTerrainParticleUpsampling",
        lambda handle, options: calls.append(("upsampling", handle, options)) or True,
    )
    terrain.renderer = terrain._create_renderer()
    assert terrain.renderer is renderer
    assert ("roughness", surface, 0.9) in calls
    assert ("color", surface, pytest.approx((1.1, 1.2, 1.3, 1.0))) in calls
    assert ("compaction", renderer, True) in calls
    assert ("heights", renderer, False) in calls
    expected_mode = (
        terrain_model_module.agxRender.ParticleMaterialMode.INHERIT_TERRAIN
        if particle_material_mode == ParticleMaterialMode.INHERIT_TERRAIN
        else terrain_model_module.agxRender.ParticleMaterialMode.DEFAULT
    )
    assert ("particle_material", renderer, expected_mode) in calls
    assert terrain.renderer is renderer
    assert sum(call[0] == "particle_material" for call in calls) == 1
    options = next(call[2] for call in calls if call[0] == "upsampling")
    assert options.enabled is (upsampling_mode != ParticleUpsamplingMode.DISABLED)
    assert options.factor == 8
    assert options.method == (
        terrain_model_module.agxRender.ParticleUpsamplingMethod.VOXEL_GRID
        if upsampling_mode == ParticleUpsamplingMode.VOXEL_GRID
        else terrain_model_module.agxRender.ParticleUpsamplingMethod.PARTICLE_BOUND
    )


def test_deformable_terrain_cfg_rejects_invalid_visual_material():
    for cfg in (
        DeformableTerrainCfg(visual_roughness=-0.1),
        DeformableTerrainCfg(visual_roughness=1.1),
        DeformableTerrainCfg(shader_diffuse_color=(1.0, -0.1, 1.0)),
    ):
        try:
            cfg.validate()
        except ValueError:
            pass
        else:
            raise AssertionError("Expected invalid terrain visual material configuration to fail validation")


@pytest.mark.parametrize("texture", [None, "textures/grid.png"])
def test_rigid_terrain_texture_is_optional_and_applied(monkeypatch, texture):
    import agxCollide

    from agxcave.agxenvs.terrains.terrain_model import RigidTerrain
    from agxcave.agxenvs.terrains.terrain_model_cfg import RigidTerrainCfg

    terrain = object.__new__(RigidTerrain)
    terrain.cfg = RigidTerrainCfg(texture=texture, texture_scale=(3.0, 5.0))
    terrain._geometry = agxCollide.Geometry(agxCollide.HeightField(3, 3, 2.0, 2.0))
    visual = object()
    calls: list[tuple] = []
    monkeypatch.setattr(terrain_model_module.agxRender, "createVisual", lambda geometry: visual)
    monkeypatch.setattr(terrain_model_module.agxRender, "setBaseColor", lambda *_: None)
    monkeypatch.setattr(
        terrain_model_module.agxRender,
        "setBaseColorTexturePath",
        lambda handle, path: calls.append(("texture", handle, path)),
    )
    monkeypatch.setattr(
        terrain_model_module.agxRender,
        "setTextureScale",
        lambda handle, scale_u, scale_v: calls.append(("scale", handle, scale_u, scale_v)),
    )
    terrain._set_visual()
    assert calls == ([] if texture is None else [("texture", visual, texture), ("scale", visual, 3.0, 5.0)])


def test_deformable_terrain_rejects_nonpositive_particle_upsampling_factor():
    with pytest.raises(ValueError, match="particle_upsampling_factor"):
        DeformableTerrainCfg(particle_upsampling_factor=0).validate()


def test_native_empty_terrain_accepts_particle_material_inheritance():
    import agx
    import agxRender
    import agxSDK
    import agxTerrain

    init = agx.AutoInit()
    sim = agxSDK.Simulation()
    terrain = agxTerrain.Terrain(8, 8, 0.25, 1.0)
    sim.add(terrain)
    try:
        renderer = agxRender.createTerrainRenderer(terrain)
        assert agxRender.setTerrainParticleMaterialMode(renderer, agxRender.ParticleMaterialMode.INHERIT_TERRAIN)
        assert agxRender.setTerrainParticleMaterialMode(renderer, agxRender.ParticleMaterialMode.DEFAULT)
    finally:
        agxRender.clearScene()
        sim.cleanup()
        del init


def test_deformable_terrain_initializes_renderer_once_and_reuses_it_on_reset(monkeypatch):
    import agx
    import agxRender
    import agxSDK

    init = agx.AutoInit()
    sim = agxSDK.Simulation()
    monkeypatch.setattr(terrain_model_module, "simulation", lambda: sim)
    create = agxRender.createTerrainRenderer
    calls = []

    def record_create(terrain):
        calls.append(terrain)
        return create(terrain)

    monkeypatch.setattr(agxRender, "createTerrainRenderer", record_create)
    try:
        terrain = DeformableTerrain(
            DeformableTerrainCfg(
                num_elements_x=8, num_elements_y=8, element_size=0.25, max_depth=1.0, visual_material=None
            )
        )
        renderer = terrain.renderer
        assert renderer.isValid()
        assert len(calls) == 1
        terrain.reset()
        terrain.reset()
        assert terrain.renderer is renderer
        assert len(calls) == 1
    finally:
        agxRender.clearScene()
        sim.cleanup()
        del init


def test_deformable_terrain_applies_soil_particle_size_scaling(sim_ctx):
    cfg = DeformableTerrainCfg(num_elements_x=11, num_elements_y=11, element_size=0.04, soil_particle_size_scaling=0.5)

    with CleanupStack() as cleanup:
        terrain = DeformableTerrain(cfg)
        cleanup.callback(terrain.close)
        assert terrain.terrain.getProperties().getSoilParticleSizeScaling() == pytest.approx(0.5)


def test_deformable_reset_retains_native_avalanche_processing(sim_ctx: SimulationContext, tmp_path: Path):
    heights = np.zeros((21, 21))
    heights[8:13, 8:13] = 0.3
    filename = tmp_path / "cliff.npz"
    np.savez(filename, heights=heights, extent=np.array([-0.4, 0.4, -0.4, 0.4]))
    with CleanupStack() as cleanup:
        terrain = DeformableTerrain(
            DeformableTerrainCfg(
                num_elements_x=21,
                num_elements_y=21,
                element_size=0.04,
                max_depth=0.5,
                terrain_material="sand_1",
                initial_compaction=0.85,
                initial_compaction_depth=0.10,
                heightfield=NpzHeightfieldCfg(filename=str(filename)),
            )
        )
        cleanup.callback(terrain.close)
        for _ in range(2):
            terrain.reset()
            assert np.array_equal(HeightScanner._height_field_heights(terrain.height_field), heights)
            for _ in range(30):
                sim_ctx.step(render=False)
            assert np.max(np.abs(heights - HeightScanner._height_field_heights(terrain.height_field))) > 0.01
