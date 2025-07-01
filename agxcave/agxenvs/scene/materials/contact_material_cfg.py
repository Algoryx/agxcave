# Viktor Wiberg | viktor.wiberg@algoryx.com

from __future__ import annotations
from typing import Literal, Tuple, Sequence, TypeAlias
from enum import IntEnum
from dataclasses import MISSING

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


# outside your class
DirectionalParam: TypeAlias = Tuple[float, ParamDirection]
TwoDirectionalParams: TypeAlias = Tuple[DirectionalParam, DirectionalParam]
DirectionalParamType: TypeAlias = DirectionalParam | TwoDirectionalParams


@configclass
class ArticulationMaterialRef:
    asset_name: str = MISSING
    asset_attribute: str = MISSING


@configclass
class TerrainMaterialRef:
    variant: TerrainMaterialVariant = MISSING


@configclass
class ContactMaterialParametersCfg:
    """
    Contact material template: Just to se what we have to choose from.
    For convenience we use CamelCase here because each param maps nicely to its
    corresponding setter in the (swigged) AGX API.
    """

    Adhesion: Tuple[float, float] | None = None
    ContactReductionMode: ContactReductionMode | None = None
    Damping: float | None = None
    EnableSurfaceFriction: bool | None = None
    FrictionCoefficient: DirectionalParamType | None = None
    ImpactCompliance: float | None = None
    MinMaxElasticRestLength: Tuple[float, float] | None = None
    Restitution: float | None = None
    RollingResistanceCoefficient: float | None = None
    RollingResistanceCompliance: float | None = None
    SurfaceViscosity: DirectionalParamType | None = None
    TangentialCohesion: DirectionalParamType | None = None
    TangentialRestitution: DirectionalParamType | None = None
    TwistingResistanceCoefficient: float | None = None
    TwistingResistanceCompliance: float | None = None
    UseContactAreaApproach: bool | None = None
    WireFrictionCoefficient: DirectionalParamType | None = None
    YoungsModulus: float | None = None


@configclass
class ContactMaterialCfg:
    entity1: ArticulationMaterialRef | TerrainMaterialRef = MISSING
    entity2: ArticulationMaterialRef | TerrainMaterialRef = MISSING

    parameters: ContactMaterialParametersCfg = MISSING
    mode: Literal["create", "configure"] = "configure"

    def __post_init__(self):
        # simple sanity: you can never do terrain↔terrain
        if all(isinstance(e, TerrainMaterialRef) for e in (self.entity1, self.entity2)):
            raise ValueError("ContactMaterial between two terrains is not supported")


# ------------ some default contact materials that rarely needs modification ----------

TOOL_TERRAIN_CFG = ContactMaterialCfg(
    entity1=ArticulationMaterialRef(asset_name="robot", asset_attribute="tool"),
    entity2=TerrainMaterialRef(variant="terrain"),  # NOTE
    mode="create",  # beacuse this CM is not set up in the OpenPLX scene
    parameters=ContactMaterialParametersCfg(
        YoungsModulus=1.0e8,
        Restitution=0.0,
        FrictionCoefficient=(0.4, ParamDirection.BOTH_PRIMARY_AND_SECONDARY),
    ),
)

TOOL_PARTICLE_CFG = ContactMaterialCfg(
    entity1=ArticulationMaterialRef(asset_name="robot", asset_attribute="tool"),
    entity2=TerrainMaterialRef(variant="particle"),  # NOTE
    mode="create",  # beacuse this CM is not set up in the OpenPLX scene
    parameters=ContactMaterialParametersCfg(
        YoungsModulus=1.0e9,
        Restitution=0.0,
        FrictionCoefficient=(0.7, ParamDirection.BOTH_PRIMARY_AND_SECONDARY),
        RollingResistanceCoefficient=0.7,
    ),
)

TRACK_TERRAIN_CFG = ContactMaterialCfg(
    entity1=ArticulationMaterialRef(asset_name="robot", asset_attribute="tracks"),
    entity2=TerrainMaterialRef(variant="terrain"),
    parameters=ContactMaterialParametersCfg(
        Restitution=0.0,
        FrictionCoefficient=(
            (1.0, ParamDirection.PRIMARY_DIRECTION),
            (0.25, ParamDirection.SECONDARY_DIRECTION),
        ),
        SurfaceViscosity=(
            (1e-6, ParamDirection.PRIMARY_DIRECTION),
            (6.0e-6, ParamDirection.SECONDARY_DIRECTION),
        ),
    ),
    mode="create",
)
