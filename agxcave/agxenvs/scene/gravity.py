from __future__ import annotations
from typing import TYPE_CHECKING

import agx
from agxPythonModules.agxRender.environment import simulation

if TYPE_CHECKING:
    from agxcave.agxenvs.scene.gravity_cfg import UniformGravityFieldCfg, PointGravityFieldCfg


class UniformGravityField:
    def __init__(self, cfg: UniformGravityFieldCfg) -> None:
        gravity = agx.UniformGravityField(agx.Vec3(cfg.x, cfg.y, cfg.z))
        simulation().setGravityField(gravity)


class PointGravityField:
    def __init__(self, cfg: PointGravityFieldCfg) -> None:
        gravity = agx.PointGravityField(agx.Vec3(cfg.x, cfg.y, cfg.z), cfg.magnitude)
        simulation().setGravityField(gravity)
