from types import SimpleNamespace

import numpy as np

from agxcave.agxenvs.terrains.heightfield_recipes_cfg import FlatCfg
from agxcave.agxenvs.terrains.heightfield_source import HeightfieldGenerator
from agxcave.agxenvs.terrains.heightfield_source_cfg import (
    HeightfieldGeneratorCfg,
    NpzHeightfieldCfg,
)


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
