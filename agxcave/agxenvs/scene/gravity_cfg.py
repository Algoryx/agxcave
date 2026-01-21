from agxcave.agxenvs.utils.configclass import configclass

@configclass
class GravityFieldCfg:
    pass

@configclass
class UniformGravityFieldCfg(GravityFieldCfg):
    x: float = 0.0
    y: float = 0.0
    z: float = -9.82

@configclass
class PointGravityFieldCfg(GravityFieldCfg):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    magnitude: float = 9.82
