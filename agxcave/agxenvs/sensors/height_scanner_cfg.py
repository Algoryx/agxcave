# Viktor Wiberg | viktor.wiberg@algoryx.com

from typing import Tuple, Literal
from dataclasses import MISSING

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.sensors import SensorCfg
from .height_scanner import HeightScanner


@configclass
class HeightScannerCfg(SensorCfg):
    class_type: type = HeightScanner

    # Name of the reference frame (must exist in simulation)
    frame_name: str = MISSING

    # grid size in meters: (length, width)
    size: Tuple[float, float] = MISSING

    # number of points (length, width)
    shape: Tuple[int, int] = MISSING

    # offset position (length, width)
    offset: Tuple[float, float] = (0.0, 0.0)

    # When to update the heightfield.
    # "step" updates at every env step and "reset" during episode reset.
    # "reset" is cheaper and should be used when the terrain is rigid.
    update_terrain_heights_every: Literal["step", "reset"] = "step"

    # Clip heights at these values
    height_range: Tuple[float, float] = (-10, 10)

    # If True, when interpolated values are requested outside of the domain of the input data,
    # a ValueError is raised. If False, then fill_value is used.
    bounds_error: bool = True

    # The value to use for points outside of the interpolation domain.
    # If None, values outside the domain are extrapolated. Default is np.nan.
    fill_value: float = float("nan")

    # if we want to visualize the markers.
    debug_vis: bool = False

    # If points are to be given relative the height of the reference_frame
    relative_heights_frame_name: str = None

    # Offset to use
    heights_offset: float = 0.0
