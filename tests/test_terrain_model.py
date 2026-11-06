from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import agxcave.agxenvs.terrains.terrain_model as terrain_model_module
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import FlatCfg
from agxcave.agxenvs.terrains.heightfield_source import HeightfieldGenerator
from agxcave.agxenvs.terrains.heightfield_source_cfg import (
    HeightfieldGeneratorCfg,
    NpzHeightfieldCfg,
)
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg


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
    assert cfg.shader_diffuse_color == (1.0, 1.0, 1.0)
    assert cfg.visual_gamma == 1.0


def test_deformable_terrain_applies_visual_material_to_renderer(monkeypatch):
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
        "setTerrainSoilParticleMeshVisualization",
        lambda handle, enabled: calls.append(("particles", handle, enabled)),
    )

    terrain: Any = object.__new__(DeformableTerrain)
    terrain._renderer = None
    terrain.terrain = object()
    terrain.sim = SimpleNamespace(add=lambda _: None)
    terrain.cfg = SimpleNamespace(
        visual_material=None,
        visual_roughness=0.9,
        visual_specular_color=(0.1, 0.2, 0.3),
        shader_diffuse_color=(1.1, 1.2, 1.3),
        visual_gamma=1.1,
        render_compaction=True,
        render_heights=False,
        debug_render_particles=True,
    )

    assert terrain.renderer is renderer
    assert ("roughness", surface, 0.9) in calls
    assert ("color", surface, pytest.approx((1.1, 1.2, 1.3, 1.0))) in calls
    assert ("compaction", renderer, True) in calls
    assert ("heights", renderer, False) in calls
    assert ("particles", renderer, True) in calls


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
