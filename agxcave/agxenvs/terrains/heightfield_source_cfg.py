from __future__ import annotations

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass

from .heightfield_recipes_cfg import AndFlatInCenterCfg, HeightfieldRecipeCfg
from .heightfield_source import (
    HeightfieldGenerator,
    HeightfieldSource,
    NpzHeightfieldSource,
)


@configclass
class HeightfieldSourceCfg(ConfigBase):
    class_type: type[HeightfieldSource] = MISSING


@configclass
class HeightfieldGeneratorCfg(HeightfieldSourceCfg):
    class_type: type[HeightfieldSource] = HeightfieldGenerator
    recipe: HeightfieldRecipeCfg = MISSING
    flat_patch: AndFlatInCenterCfg | None = None
    """Optional flat center applied after the recipe, including difficulty scaling."""


@configclass
class NpzHeightfieldCfg(HeightfieldSourceCfg):
    class_type: type[HeightfieldSource] = NpzHeightfieldSource
    filename: str = MISSING
