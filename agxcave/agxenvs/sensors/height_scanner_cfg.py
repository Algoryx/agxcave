# Viktor Wiberg | viktor.wiberg@algoryx.com

from typing import Literal, Tuple

from agxcave.agxenvs.utils.configclass import MISSING, configclass
from agxcave.agxenvs.sensors import SensorCfg
from .height_scanner import HeightScanner


@configclass
class HeightScannerCfg(SensorCfg):
    class_type: type = HeightScanner

    # Name of the AGX geometry that owns the height field to scan.
    height_field_geometry_name: str = MISSING

    # Where the scanner pose is defined.
    origin_type: Literal["body", "observer", "world"] = "observer"

    # Required for "body" and "observer"; ignored for "world".
    origin_name: str | None = None

    # translational offset from the origin frame
    origin_offset: tuple[float, float, float] = (0, 0, 0)

    # Rotation as angle-axis (angle in rad, (ax, ay, az))
    origin_rotation: tuple[float, tuple[float, float, float]] = (0, (1, 0, 0))

    # grid size in meters: (length, width)
    size: Tuple[float, float] = MISSING

    # number of points (length, width)
    shape: Tuple[int, int] = MISSING

    # offset position (length, width)
    offset: Tuple[float, float] = (0.0, 0.0)

    # The heightfield is always refreshed during reset.
    # "step" also refreshes before each new sensor sample.
    # "reset" is cheaper and should be used when the terrain is rigid.
    update_terrain_heights_every: Literal["step", "reset"] = "step"

    height_read_mode: Literal["snapshot", "live"] = "snapshot"
    """Snapshot copies terrain at the configured refresh times.

    Live mode reads a fresh native vertex view for each height query, avoiding
    whole-grid copies. It requires step refresh and zero update_period. Sensor
    data still follows normal buffering, while explicit point/grid queries read
    current native heights. Reads must run synchronously with physics/reset
    paused. Suitable for small scans on deforming terrain; other tasks retain
    snapshot behavior unless they opt in.
    """

    # Clip heights at these values
    height_range: Tuple[float, float] = (-10, 10)

    # If True, when interpolated values are requested outside of the domain of the input data,
    # a ValueError is raised. If False, then fill_value is used.
    bounds_error: bool = True

    # The value to use for points outside of the interpolation domain.
    # If None, values outside the domain are extrapolated. Default is np.nan.
    fill_value: float | None = float("nan")

    # if we want to visualize the markers.
    debug_vis: bool = False

    # If points are to be given relative the height of the reference_frame
    relative_heights_frame_name: str | None = None

    # Offset to use
    heights_offset: float = 0.0

    def __post_init__(self):
        if self.origin_type in ("body", "observer") and not self.origin_name:
            raise ValueError("origin_name must be set when origin_type is 'body' or 'observer'.")

    def validate(self) -> None:
        super().validate()
        if self.height_read_mode not in ("snapshot", "live"):
            raise ValueError("HeightScannerCfg.height_read_mode must be 'snapshot' or 'live'.")
        if self.height_read_mode == "live" and (
            self.update_terrain_heights_every != "step" or self.update_period != 0.0
        ):
            raise ValueError("Live height queries require step terrain refresh and update_period=0.")
