from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import agxcave.agxenvs.terrains.terrain_model as terrain_model_module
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
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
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
    assert cfg.visual_specular_color == (0.0, 0.0, 0.0)
    assert cfg.shader_diffuse_color == (2.0, 2.0, 2.0)
    assert cfg.visual_gamma == 1.0


def test_deformable_terrain_applies_visual_material_to_renderer(monkeypatch):
    calls: list[tuple] = []
    node = object()
    shader_state = {"enabled": True}

    class FakeSceneDecorator:
        def getEnableShaderState(self):
            return shader_state["enabled"]

    class FakeApplication:
        def getSceneDecorator(self):
            return FakeSceneDecorator()

    class FakeRenderer:
        def __init__(self, terrain, visual_root):
            calls.append(("create", terrain, visual_root))

        def getNode(self):
            return node

        def setRenderCompaction(self, enabled):
            calls.append(("compaction", enabled))

        def setRenderHeights(self, enabled, height_range):
            calls.append(("heights", enabled, height_range))

        def setRenderSoilParticles(self, enabled):
            calls.append(("particles", enabled))

    visual_root = object()
    monkeypatch.setattr(terrain_model_module, "application", lambda: FakeApplication())
    monkeypatch.setattr(terrain_model_module, "root", lambda: visual_root)
    monkeypatch.setattr(terrain_model_module.agxOSG, "TerrainVoxelRenderer", FakeRenderer)
    monkeypatch.setattr(
        terrain_model_module.agxOSG,
        "setRoughness",
        lambda material_node, roughness, override: calls.append(("roughness", material_node, roughness, override)),
    )

    def record_specular(material_node, color, override):
        calls.append(
            (
                "specular",
                material_node,
                (color.x(), color.y(), color.z(), color.w()),
                override,
            )
        )

    monkeypatch.setattr(terrain_model_module.agxOSG, "setSpecularColor", record_specular)

    def record_diffuse(material_node, color, override):
        calls.append(
            (
                "diffuse",
                material_node,
                (color.x(), color.y(), color.z(), color.w()),
                override,
            )
        )

    monkeypatch.setattr(terrain_model_module.agxOSG, "setDiffuseColor", record_diffuse)
    monkeypatch.setattr(
        terrain_model_module.agxOSG,
        "setGamma",
        lambda material_node, gamma, override: calls.append(("gamma", material_node, gamma, override)),
    )

    terrain: Any = object.__new__(DeformableTerrain)
    terrain.terrain = object()
    terrain.sim = SimpleNamespace(add=lambda _: None)
    terrain.cfg = SimpleNamespace(
        visual_roughness=0.9,
        visual_specular_color=(0.1, 0.2, 0.3),
        shader_diffuse_color=(1.1, 1.2, 1.3),
        visual_gamma=1.1,
        render_compaction=True,
        render_heights=False,
        debug_render_particles=True,
    )

    renderer = terrain.renderer

    assert isinstance(renderer, FakeRenderer)
    assert ("roughness", node, 0.9, True) in calls
    assert ("specular", node, pytest.approx((0.1, 0.2, 0.3, 1.0)), True) in calls
    assert ("diffuse", node, pytest.approx((1.1, 1.2, 1.3, 1.0)), True) in calls
    assert ("gamma", node, 1.1, True) in calls

    calls.clear()
    shader_state["enabled"] = False
    terrain_without_shaders: Any = object.__new__(DeformableTerrain)
    terrain_without_shaders.terrain = object()
    terrain_without_shaders.sim = SimpleNamespace(add=lambda _: None)
    terrain_without_shaders.cfg = terrain.cfg

    terrain_without_shaders.renderer

    assert not any(call[0] == "diffuse" for call in calls)


def test_deformable_terrain_cfg_rejects_invalid_visual_material():
    for cfg in (
        DeformableTerrainCfg(visual_roughness=-0.1),
        DeformableTerrainCfg(visual_roughness=1.1),
        DeformableTerrainCfg(visual_specular_color=(0.0, 0.0, 1.1)),
        DeformableTerrainCfg(shader_diffuse_color=(1.0, -0.1, 1.0)),
        DeformableTerrainCfg(visual_gamma=0.0),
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
    import agxOSG
    import osg

    from agxcave.agxenvs.terrains.terrain_model import RigidTerrain
    from agxcave.agxenvs.terrains.terrain_model_cfg import RigidTerrainCfg

    terrain = object.__new__(RigidTerrain)
    terrain.cfg = RigidTerrainCfg(texture=texture, texture_scale=(3.0, 5.0))
    terrain._geometry = agxCollide.Geometry(agxCollide.HeightField(3, 3, 2.0, 2.0))
    visual_root = osg.Group()
    monkeypatch.setattr(terrain_model_module, "root", lambda: visual_root)
    calls = []
    original = agxOSG.setTexture

    def apply_texture(node, path, repeat, mode, scale_u, scale_v):
        calls.append((path, repeat, mode, scale_u, scale_v))
        return original(node, path, repeat, mode, scale_u, scale_v)

    monkeypatch.setattr(agxOSG, "setTexture", apply_texture)
    terrain._set_visual()
    assert calls == ([] if texture is None else [(texture, True, agxOSG.DIFFUSE_TEXTURE, 3.0, 5.0)])


def test_deformable_terrain_applies_soil_particle_size_scaling(sim_ctx):
    cfg = DeformableTerrainCfg(num_elements_x=11, num_elements_y=11, element_size=0.04, soil_particle_size_scaling=0.5)

    with CleanupStack() as cleanup:
        terrain = DeformableTerrain(cfg)
        cleanup.callback(terrain.close)
        assert terrain.terrain.getProperties().getSoilParticleSizeScaling() == pytest.approx(0.5)
