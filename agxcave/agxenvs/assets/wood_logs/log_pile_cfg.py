from typing import List, Sequence
from dataclasses import MISSING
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
    class_type: type = Log
    diameter: float = MISSING
    length: float = MISSING
    color: List[float] | None = None
    num_boxes: int | None = None
    skew: float = 1.1
    sigma: float = 0.5
    log_mesh: int | None = None
    mesh_file: str | None = None


@configclass
class LogPileCfg(RigidBodyCollectionCfg):
    class_type: type = Pile
    wood_log_cfg: WoodLogCfg = MISSING
    rigid_bodies: dict[str, RigidBodyCfg] = {}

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
