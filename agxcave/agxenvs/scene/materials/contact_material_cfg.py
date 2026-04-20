# Viktor Wiberg | viktor.wiberg@algoryx.com

from __future__ import annotations
from typing import Literal, Tuple, TypeAlias
from enum import IntEnum
from dataclasses import MISSING

import agx

from agxcave.agxenvs.utils.configclass import configclass


TerrainMaterialVariant = Literal["terrain", "particle"]


class ContactReductionMode(IntEnum):
    REDUCE_NONE = 0
    REDUCE_GEOMETRY = 1
    REDUCE_ALL = 2


class ParamDirection(IntEnum):
    PRIMARY_DIRECTION = 0
    SECONDARY_DIRECTION = 1
    BOTH_PRIMARY_AND_SECONDARY = 2


DirectionalParam: TypeAlias = Tuple[float, ParamDirection]
TwoDirectionalParams: TypeAlias = Tuple[DirectionalParam, DirectionalParam]
DirectionalParamType: TypeAlias = DirectionalParam | TwoDirectionalParams


@configclass
class AssetMaterialRef:
    asset_name: str = MISSING
    asset_attribute: str | None = None


@configclass
class TerrainMaterialRef:
    variant: TerrainMaterialVariant = MISSING


@configclass
class ContactMaterialParametersCfg:
    """
    Contact material template: Just to se what we have to choose from.
    During runtime these are converted to CamelCase, which maps to their
    corresponding setter in the (swigged) AGX API.
    """

    adhesion: Tuple[float, float] | None = None
    contact_reduction_mode: ContactReductionMode | None = None
    damping: float | None = None
    enable_surface_friction: bool | None = None
    friction_coefficient: float | DirectionalParamType | None = None
    impact_compliance: float | None = None
    min_max_elastic_rest_length: Tuple[float, float] | None = None
    restitution: float | None = None
    rolling_resistance_coefficient: float | None = None
    rolling_resistance_compliance: float | None = None
    surface_viscosity: float | DirectionalParamType | None = None
    tangential_cohesion: float | DirectionalParamType | None = None
    tangential_restitution: float | DirectionalParamType | None = None
    twisting_resistance_coefficient: float | None = None
    twisting_resistance_compliance: float | None = None
    use_contact_area_approach: bool | None = None
    wire_friction_coefficient: float | DirectionalParamType | None = None
    youngs_modulus: float | None = None


# NOTE: There are a lot more options here
friction_models = agx.ScaleBoxFrictionModel | agx.IterativeProjectedConeFriction


@configclass
class FrictionModelCfg:
    model: type[friction_models] = agx.ScaleBoxFrictionModel
    solve: agx.FrictionModel = agx.FrictionModel.DIRECT


@configclass
class ContactMaterialCfg:
    entity1: AssetMaterialRef | TerrainMaterialRef = MISSING
    entity2: AssetMaterialRef | TerrainMaterialRef = MISSING

    parameters: ContactMaterialParametersCfg = MISSING
    friction_model: FrictionModelCfg | None = None
    mode: Literal["create", "configure"] = "configure"

    def __post_init__(self):
        # simple sanity: you can never do terrain↔terrain
        if all(isinstance(e, TerrainMaterialRef) for e in (self.entity1, self.entity2)):
            raise ValueError("ContactMaterial between two terrains is not supported")


# ------------ some default contact materials that rarely needs modification ----------

TOOL_TERRAIN_CFG = ContactMaterialCfg(
    entity1=AssetMaterialRef(asset_name="robot", asset_attribute="tool"),
    entity2=TerrainMaterialRef(variant="terrain"),  # NOTE
    mode="create",  # because this CM is not set up in the OpenPLX scene
    parameters=ContactMaterialParametersCfg(
        youngs_modulus=1.0e8,
        restitution=0.0,
        friction_coefficient=(0.4, ParamDirection.BOTH_PRIMARY_AND_SECONDARY),
    ),
)

TOOL_PARTICLE_CFG = ContactMaterialCfg(
    entity1=AssetMaterialRef(asset_name="robot", asset_attribute="tool"),
    entity2=TerrainMaterialRef(variant="particle"),  # NOTE
    mode="create",  # beacause this CM is not set up in the OpenPLX scene
    parameters=ContactMaterialParametersCfg(
        youngs_modulus=1.0e9,
        restitution=0.0,
        friction_coefficient=(0.7, ParamDirection.BOTH_PRIMARY_AND_SECONDARY),
        rolling_resistance_coefficient=0.7,
    ),
)

TRACK_TERRAIN_CFG = ContactMaterialCfg(
    entity1=AssetMaterialRef(asset_name="robot", asset_attribute="tracks"),
    entity2=TerrainMaterialRef(variant="terrain"),
    parameters=ContactMaterialParametersCfg(
        restitution=0.0,
        friction_coefficient=(
            (1.0, ParamDirection.PRIMARY_DIRECTION),
            (0.25, ParamDirection.SECONDARY_DIRECTION),
        ),
        surface_viscosity=(
            (1e-6, ParamDirection.PRIMARY_DIRECTION),
            (6.0e-6, ParamDirection.SECONDARY_DIRECTION),
        ),
    ),
    mode="create",  # because this CM is not set up in the OpenPLX scene
)


TIRE_TERRAIN_CFG = ContactMaterialCfg(
    entity1=AssetMaterialRef(asset_name="robot", asset_attribute="tires"),
    entity2=TerrainMaterialRef(variant="terrain"),
    parameters=ContactMaterialParametersCfg(
        restitution=0.0,
        friction_coefficient=(
            (1.0, ParamDirection.PRIMARY_DIRECTION),
            (1.0, ParamDirection.SECONDARY_DIRECTION),
        ),
    ),
    mode="create",  # because this CM is not set up in the OpenPLX scene
)


# Stone ↔ deformable terrain height-field
STONE_TERRAIN_CFG = ContactMaterialCfg(
    entity1     = AssetMaterialRef(asset_name="stone"),
    entity2     = TerrainMaterialRef(variant="terrain"),
    mode        = "create",                       # force creation at load time
    parameters  = ContactMaterialParametersCfg(
        youngs_modulus           = 3.0e10,        # Pa, stiff like granite
        restitution              = 0.1,           # a bit of bounce
        friction_coefficient     = 0.8,           # gritty sliding on soil
        rolling_resistance_coefficient = 0.2,     # stops endless rolling
    ),
)

# Stone ↔ loose soil particles
STONE_PARTICLE_CFG = ContactMaterialCfg(
    entity1     = AssetMaterialRef(asset_name="stone"),
    entity2     = TerrainMaterialRef(variant="particle"),
    mode        = "create",
    parameters  = ContactMaterialParametersCfg(
        youngs_modulus       = 3.0e10,
        restitution          = 0.05,
        friction_coefficient = 0.9,               # high to keep stones from skating
    ),
)

LOG_TERRAIN_CFG = ContactMaterialCfg(
    entity1     = AssetMaterialRef(asset_name="log_pile"),
    entity2     = TerrainMaterialRef(variant="terrain"),
    mode        = "create",                       # force creation at load time
    parameters  = ContactMaterialParametersCfg(
        youngs_modulus           = 10e7,
        restitution              = 0.0,
        friction_coefficient     = 1.0,           # gritty sliding on soil
        rolling_resistance_coefficient = 1.0,     # stops endless rolling
    ),
)

TOOL_LOG_CFG = ContactMaterialCfg(
    entity1     = AssetMaterialRef(asset_name="robot", asset_attribute='tool'),
    entity2     = AssetMaterialRef(asset_name="log_pile"),
    mode        = "create",                       # force creation at load time
    parameters  = ContactMaterialParametersCfg(
        youngs_modulus           = 10e9,
        restitution              = 0.0,
        friction_coefficient     = 1.0,           # gritty sliding on soil
    ),
    friction_model=FrictionModelCfg()
)
