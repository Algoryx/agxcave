from __future__ import annotations

from dataclasses import field

from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .artificial_terrains_cfg import ArtificialTerrainCfg
from .heightfield_source import ArtificialHeightfieldSource, HeightfieldSource, NpzHeightfieldSource


@configclass
class HeightfieldSourceCfg:
    class_type: type[HeightfieldSource] = MISSING


@configclass
class ArtificialHeightfieldSourceCfg(HeightfieldSourceCfg):
    class_type: type[HeightfieldSource] = ArtificialHeightfieldSource
    modules: list | ArtificialTerrainCfg = field(default_factory=lambda: [("Plane", None)])


@configclass
class NpzHeightfieldSourceCfg(HeightfieldSourceCfg):
    class_type: type[HeightfieldSource] = NpzHeightfieldSource
    filename: str = MISSING
