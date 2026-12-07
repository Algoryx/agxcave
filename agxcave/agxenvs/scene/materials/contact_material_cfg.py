# Viktor Wiberg | viktor.wiberg@algoryx.com

from __future__ import annotations
from typing import Any, Literal, Tuple, TypeAlias, Callable
from enum import IntEnum

import agx

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass
from .contact_material import ContactMaterial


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
class AssetMaterialRef(ConfigBase):
    asset_name: str = MISSING
    material_name: str = MISSING


@configclass
class TerrainMaterialRef(ConfigBase):
    variant: TerrainMaterialVariant = MISSING


@configclass
class ContactMaterialParametersCfg(ConfigBase):
    """
    Contact material template: Just to se what we have to choose from.
    During runtime these are converted to CamelCase, which maps to their
    corresponding setter in the (swigged) AGX API.
    """

    adhesion: Tuple[float, float] | None = None
    contact_reduction_mode: ContactReductionMode | None = None
    attenuation: float | None = None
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
class FrictionModelCfg(ConfigBase):
    """Friction model setup for a contact material."""

    model: type[friction_models] = agx.ScaleBoxFrictionModel
    solve: agx.FrictionModel = agx.FrictionModel.DIRECT

    # Rare escape hatch for scene-dependent friction models.
    factory: Callable[..., agx.FrictionModel] | None = None
    params: dict[str, Any] = dict()


@configclass
class ContactMaterialCfg(ConfigBase):
    """Configure a material pair, creating its contact material if missing."""

    class_type: type[ContactMaterial] = ContactMaterial

    entity1: AssetMaterialRef = MISSING
    entity2: AssetMaterialRef | TerrainMaterialRef = MISSING

    parameters: ContactMaterialParametersCfg = MISSING
    friction_model: FrictionModelCfg | None = None
