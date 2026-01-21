from agxcave.agxenvs.utils.configclass import configclass

@configclass
class GravityFieldCfg:
    pass

@configclass
class UniformGravityFieldCfg(GravityFieldCfg):
    x: float
    y: float
    z: float

class PointGravityFieldCfg(GravityFieldCfg):
    x: float
    y: float
    z: float
    magnitude: float
