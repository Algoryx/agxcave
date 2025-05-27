# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass

@configclass
class BaseHeightFnCfg:
    """Pick the shape of your height field."""
    type: str = MISSING

@configclass
class FlatFnCfg(BaseHeightFnCfg):
    type: str = "flat"
    # no extra params

@configclass
class GaussianFnCfg(BaseHeightFnCfg):
    type: str = "gaussian"
    amplitude: float = 1.0
    sigma_x: float = 1.0
    sigma_y: float = 1.0
    center: tuple[float, float] = (0.0, 0.0)

@configclass
class SinusoidFnCfg(BaseHeightFnCfg):
    type: str = "sinusoid"
    amplitude: float = 1.0
    freq_x: float = 1.0
    freq_y: float = 1.0

@configclass
class RadialFnCfg(BaseHeightFnCfg):
    type: str = "radial"
    amplitude: float = 1.0
    R: float = 1.15
    deltaR: float = 0.2
    n: int   = 1
    offset_x: float = 0.55

# union of all supported height-fn configs
HeightFnCfg = FlatFnCfg | GaussianFnCfg | SinusoidFnCfg | RadialFnCfg


