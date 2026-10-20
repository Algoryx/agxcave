from __future__ import annotations

from typing import Sequence

import numpy as np

from agxcave.agxenvs.assets import RigidBodyCfg, RigidBodyCollectionCfg
from agxcave.agxenvs.scene.materials.contact_material import (
    ContactMaterialParametersCfg,
)
from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .log_pile import LogPile
from .wood_log import Log


@configclass
class WoodLogCfg(RigidBodyCfg):
    class_type: type = Log
    diameter: float = 0.4
    length: float = 5.5
    num_boxes: int | None = None
    color = (0.4, 0.2, 0.2)
    skew: float = 1.1
    sigma: float = 0.5
    num_segments: int = 8
    bend_angle_sigma: float = np.pi / 160
    taper_ratio: float = 0.985
    # Optional (X, Z) bend angles per segment, for exact geometry reconstruction.
    segment_bends: tuple[tuple[float, float], ...] | None = None
    log_mesh: int | None = None
    mesh_file: str | None = None
    material_name = "LogMaterial"


@configclass
class LogPileCfg(RigidBodyCollectionCfg):
    class_type: type = LogPile
    wood_log_cfg: WoodLogCfg = MISSING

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
