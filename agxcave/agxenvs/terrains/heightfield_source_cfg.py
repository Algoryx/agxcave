from __future__ import annotations

from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .heightfield_recipes_cfg import HeightfieldRecipeCfg
from .heightfield_source import (
    HeightfieldGenerator,
    HeightfieldSource,
    NpzHeightfieldSource,
)


@configclass
class HeightfieldSourceCfg:
    class_type: type[HeightfieldSource] = MISSING


@configclass
class HeightfieldGeneratorCfg(HeightfieldSourceCfg):
    class_type: type[HeightfieldSource] = HeightfieldGenerator
    recipe: HeightfieldRecipeCfg = MISSING


@configclass
class NpzHeightfieldCfg(HeightfieldSourceCfg):
    class_type: type[HeightfieldSource] = NpzHeightfieldSource
    filename: str = MISSING
