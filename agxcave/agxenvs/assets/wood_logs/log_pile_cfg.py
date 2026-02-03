from typing import List, Sequence
from dataclasses import MISSING, _MISSING_TYPE
import numpy as np

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets import RigidBodyCfg, RigidBodyCollectionCfg
from agxcave.agxenvs.scene.materials.contact_material import (
    ContactMaterialParametersCfg,
)
from .log_pile import Pile
from .wood_log import Log


@configclass
class WoodLogCfg(RigidBodyCfg):
    class_type: type | _MISSING_TYPE = Log
    diameter: float = 0.4
    length: float = 5.5
    num_boxes: int | None = None
    color = (0.4, 0.2, 0.2)
    skew: float = 1.1
    sigma: float = 0.5
    log_mesh: int | None = None
    mesh_file: str | None = None
    material_name = "LogMaterial"


@configclass
class LogPileCfg(RigidBodyCollectionCfg):
    class_type: type | _MISSING_TYPE = Pile
    wood_log_cfg: WoodLogCfg | _MISSING_TYPE = MISSING

    num_logs: int = 3
    yaw: float = 0.5 * np.pi
    position: Sequence[float] = (-1.0, -4.0, 0.0)
    sigma_pos: float = 0.0
    sigma_rot: float = 0.0


LOG_LOG_CM_PARAMS = ContactMaterialParametersCfg(
    youngs_modulus=11e8,  # Pa
    restitution=0.0,
    friction_coefficient=1.0,
    rolling_resistance_coefficient=0.2,  # stops endless rolling
)
