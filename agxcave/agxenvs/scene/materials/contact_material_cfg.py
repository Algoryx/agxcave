# Viktor Wiberg | viktor.wiberg@algoryx.com

from __future__ import annotations
from typing import Type
from dataclasses import MISSING

import agx

from agxcave.agxenvs.utils.configclass import configclass


@configclass
class ContactMaterialBaseCfg:
    asset_name: str = MISSING
    class_type: Type = MISSING


@configclass
class ExcavatorTerrainContactMaterialCfg(ContactMaterialBaseCfg):
    bucket_material_name: str = "excavator.bucket_material"
    track_material_name: str = "excavator.track_material"

    # -------- Track-terrain -----------#
    track_terrain_restitution: float = 0.0

    friction_coeff_primary: float = 1.0
    friction_coeff_secondary: float = 0.25

    surface_viscosity_primary: float = 1.0e-6
    surface_viscosity_secondary: float = 6.0e-6

    friction_model_cls: Type[agx.FrictionModel] = agx.ConstantNormalForceOrientedBoxFrictionModel

    # -------- bucket-terrain -----------#
    bucket_terrain_restitution: float = 0.0
    bucket_terrain_youngs: float = 1.0e8
    bucket_terrain_friction_coeff: float = 0.4

    # -------- bucket-particle -----------#
    bucket_particle_youngs: float = 1e9
    bucket_particle_restitution: float = 0.0
    bucket_particle_friction_coeff: float = 0.7
    bucket_particle_rr_coeff: float = 0.7  # rolling resistance
