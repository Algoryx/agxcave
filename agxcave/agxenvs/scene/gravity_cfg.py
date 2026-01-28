from dataclasses import MISSING
from typing import Any, Type, ClassVar

import agx
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.scene.gravity import UniformGravityField, PointGravityField 

@configclass
class GravityFieldCfg:
    class_type: ClassVar[Type[Any]] = MISSING
    x: float = 0.0
    y: float = 0.0
    z: float = -agx.GRAVITY_ACCELERATION

@configclass
class UniformGravityFieldCfg(GravityFieldCfg):
    class_type = UniformGravityField

@configclass
class PointGravityFieldCfg(GravityFieldCfg):
    class_type = PointGravityField
    magnitude: float = agx.GRAVITY_ACCELERATION
    class_type = PointGravityField
    
