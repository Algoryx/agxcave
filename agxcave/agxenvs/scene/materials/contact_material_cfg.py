# Viktor Wiberg | viktor.wiberg@algoryx.com

from __future__ import annotations
from typing import Literal, Tuple, TypeAlias, Union, Callable, Optional
from enum import IntEnum
from dataclasses import MISSING

import agx
import agxSDK

from agxcave.agxenvs.utils.configclass import configclass
#from agxcave.agxenvs.assets import Articulation
#from agxcave.agxenvs.terrains import TerrainModel
#from agxcave.agxenvs.scene.materials.material import set_material_parameters_from_cfg
#from agxcave.agxenvs.assets import MeshObject

# Type definitions
TerrainMaterialVariant = Literal["terrain", "particle"]

class ContactReductionMode(IntEnum):
    REDUCE_NONE = 0
    REDUCE_GEOMETRY = 1
    REDUCE_ALL = 2

class ParamDirection(IntEnum):
    PRIMARY_DIRECTION = 0
    SECONDARY_DIRECTION = 1
    BOTH_PRIMARY_AND_SECONDARY = 2

# Updated type aliases - use plain types for Hydra compatibility
DirectionalParam: TypeAlias = Tuple[float, float]  # Changed: no enum, just two values
TwoDirectionalParams: TypeAlias = Tuple[float, float]  # Simplified to tuple of floats
DirectionalParamType: TypeAlias = Union[float, Tuple[float, float]]  # Plain types only

@configclass
class AssetMaterialRef:
    asset_name: str = MISSING
    asset_attribute: str | None = None

@configclass
class TerrainMaterialRef:
    variant: TerrainMaterialVariant = MISSING

@configclass
<<<<<<< HEAD
class RigidObjectMaterialRef:
    asset_name: str = MISSING

@configclass
=======
>>>>>>> 51a6d0c9ae99ed68b711fd87a08af551915be2b0
class ContactMaterialParametersCfg:
    """
    Contact material parameters configuration.
    
    All directional parameters use plain floats or float tuples for Hydra compatibility.
    - Single float: same value for both directions
    - (float, float): (primary_direction_value, secondary_direction_value)
    """
    adhesion: Union[Tuple[float, float], None] = None
    contact_reduction_mode: Union[ContactReductionMode, None] = None
    damping: Union[float, None] = None
    enable_surface_friction: Union[bool, None] = None
    friction_coefficient: Union[float, Tuple[float, float], None] = None
    impact_compliance: Union[float, None] = None
    min_max_elastic_rest_length: Union[Tuple[float, float], None] = None
    restitution: Union[float, None] = None
    rolling_resistance_coefficient: Union[float, None] = None
    rolling_resistance_compliance: Union[float, None] = None
    surface_viscosity: Union[float, Tuple[float, float], None] = None
    tangential_cohesion: Union[float, Tuple[float, float], None] = None
    tangential_restitution: Union[float, Tuple[float, float], None] = None
    twisting_resistance_coefficient: Union[float, None] = None
    twisting_resistance_compliance: Union[float, None] = None
    use_contact_area_approach: Union[bool, None] = None
    wire_friction_coefficient: Union[float, Tuple[float, float], None] = None
    youngs_modulus: Union[float, None] = None

@configclass
class ContactMaterialCfg:
<<<<<<< HEAD
    entity1: Union[ArticulationMaterialRef, TerrainMaterialRef, RigidObjectMaterialRef] = MISSING
    entity2: Union[ArticulationMaterialRef, TerrainMaterialRef, RigidObjectMaterialRef] = MISSING
=======
    entity1: AssetMaterialRef | TerrainMaterialRef = MISSING
    entity2: AssetMaterialRef | TerrainMaterialRef = MISSING

>>>>>>> 51a6d0c9ae99ed68b711fd87a08af551915be2b0
    parameters: ContactMaterialParametersCfg = MISSING
    mode: Literal["create", "configure"] = "configure"

    def __post_init__(self):
        # Simple sanity: you can never do terrain↔terrain
        if all(isinstance(e, TerrainMaterialRef) for e in (self.entity1, self.entity2)):
            raise ValueError("ContactMaterial between two terrains is not supported")

# ------------ Default contact materials (Hydra-compatible) ----------

TOOL_TERRAIN_CFG = ContactMaterialCfg(
<<<<<<< HEAD
    entity1=ArticulationMaterialRef(asset_name="robot", asset_attribute="tool"),
    entity2=TerrainMaterialRef(variant="terrain"),
    mode="create",
=======
    entity1=AssetMaterialRef(asset_name="robot", asset_attribute="tool"),
    entity2=TerrainMaterialRef(variant="terrain"),  # NOTE
    mode="create",  # because this CM is not set up in the OpenPLX scene
>>>>>>> 51a6d0c9ae99ed68b711fd87a08af551915be2b0
    parameters=ContactMaterialParametersCfg(
        youngs_modulus=1.0e8,
        restitution=0.0,
        friction_coefficient=0.4,  # Single value - same for both directions
    ),
)

TOOL_PARTICLE_CFG = ContactMaterialCfg(
<<<<<<< HEAD
    entity1=ArticulationMaterialRef(asset_name="robot", asset_attribute="tool"),
    entity2=TerrainMaterialRef(variant="particle"),
    mode="create",
=======
    entity1=AssetMaterialRef(asset_name="robot", asset_attribute="tool"),
    entity2=TerrainMaterialRef(variant="particle"),  # NOTE
    mode="create",  # beacause this CM is not set up in the OpenPLX scene
>>>>>>> 51a6d0c9ae99ed68b711fd87a08af551915be2b0
    parameters=ContactMaterialParametersCfg(
        youngs_modulus=1.0e9,
        restitution=0.0,
        friction_coefficient=0.7,  # Single value - same for both directions
        rolling_resistance_coefficient=0.7,
    ),
)

TRACK_TERRAIN_CFG = ContactMaterialCfg(
    entity1=AssetMaterialRef(asset_name="robot", asset_attribute="tracks"),
    entity2=TerrainMaterialRef(variant="terrain"),
    parameters=ContactMaterialParametersCfg(
        restitution=0.0,
        friction_coefficient= 0.6, # (1.0, 0.25),  # (primary, secondary) values
        surface_viscosity= 1e-6, # (1e-6, 6.0e-6),  # (primary, secondary) values
    ),
    mode="create",
)


TIRE_TERRAIN_CFG = ContactMaterialCfg(
    entity1=AssetMaterialRef(asset_name="robot", asset_attribute="tires"),
    entity2=TerrainMaterialRef(variant="terrain"),
    parameters=ContactMaterialParametersCfg(
        restitution=0.0,
        friction_coefficient=1.0,  # Single value - same for both directions
    ),
    mode="create",
)

STONE_TERRAIN_CFG = ContactMaterialCfg(
<<<<<<< HEAD
    entity1=RigidObjectMaterialRef(asset_name="stone"),
    entity2=TerrainMaterialRef(variant="terrain"),
    mode="create",
    parameters=ContactMaterialParametersCfg(
        youngs_modulus=3.0e10,
        restitution=0.1,
        friction_coefficient=0.8,
        rolling_resistance_coefficient=0.2,
=======
    entity1     = AssetMaterialRef(asset_name="stone"),
    entity2     = TerrainMaterialRef(variant="terrain"),
    mode        = "create",                       # force creation at load time
    parameters  = ContactMaterialParametersCfg(
        youngs_modulus           = 3.0e10,        # Pa, stiff like granite
        restitution              = 0.1,           # a bit of bounce
        friction_coefficient     = 0.8,           # gritty sliding on soil
        rolling_resistance_coefficient = 0.2,     # stops endless rolling
>>>>>>> 51a6d0c9ae99ed68b711fd87a08af551915be2b0
    ),
)

STONE_PARTICLE_CFG = ContactMaterialCfg(
<<<<<<< HEAD
    entity1=RigidObjectMaterialRef(asset_name="stone"),
    entity2=TerrainMaterialRef(variant="particle"),
    mode="create",
    parameters=ContactMaterialParametersCfg(
        youngs_modulus=3.0e10,
        restitution=0.05,
        friction_coefficient=0.9,
    ),
)
=======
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
)
>>>>>>> 51a6d0c9ae99ed68b711fd87a08af551915be2b0
