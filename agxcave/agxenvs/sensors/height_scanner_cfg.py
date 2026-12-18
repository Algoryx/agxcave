from typing import Literal, Tuple

from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .height_scanner import HeightScanner
from .sensor_anchor_cfg import SensorAnchorCfg
from .sensor_cfg import SensorCfg


@configclass
class HeightScannerCfg(SensorCfg):
    """Configuration of a sensor that samples terrain heights on a regular grid."""

    class_type: type = HeightScanner

    height_field_geometry_name: str = MISSING
    """Name of the AGX geometry containing the height field to scan."""

    anchor: SensorAnchorCfg = SensorAnchorCfg()
    """Defines the frame that positions and orients the scan grid."""

    size: Tuple[float, float] = MISSING
    """Grid length and width in meters.

    A negative span reverses that axis's sample order.
    """

    shape: Tuple[int, int] = MISSING
    """Number of samples along the grid's length and width."""

    offset: Tuple[float, float] = (0.0, 0.0)
    """Offset of the grid center along its length and width axes, in meters."""

    update_terrain_heights_every: Literal["step", "reset"] = "step"
    """Refresh rate of cached terrain heights.

    The heightfield is always refreshed during reset.
    ``"step"`` also refreshes before each new sensor sample.
    ``"reset"`` is cheaper and should be used when the terrain is rigid.
    """

    height_read_mode: Literal["snapshot", "live"] = "snapshot"
    """Snapshot copies terrain at the configured refresh times.

    Live mode reads a fresh native vertex view for each height query, avoiding
    whole-grid copies. It requires step refresh and zero update_period. Sensor
    data still follows normal buffering, while explicit point/grid queries read
    current native heights. Reads must run synchronously with physics/reset
    paused. Suitable for small scans on deforming terrain; other tasks retain
    snapshot behavior unless they opt in.
    """

    height_range: Tuple[float, float] = (-10, 10)
    """Minimum and maximum heights used when clipping and scaling."""

    bounds_error: bool = True
    """If True, Raise ``ValueError`` for samples outside the height field."""

    fill_value: float | None = float("nan")
    """Value outside the height field when ``bounds_error`` is False. Use ``None`` to extrapolate."""

    debug_vis: bool = False
    """Draw a marker at each terrain sample."""

    relative_heights_frame_name: str | None = None
    """Name of the observer frame whose world Z position defines the height reference.

    If ``None``, report terrain heights in world coordinates.
    """

    heights_offset: float = 0.0
    """Vertical offset of the height reference, in meters."""

    def validate(self) -> None:
        super().validate()
        if self.height_read_mode not in ("snapshot", "live"):
            raise ValueError("HeightScannerCfg.height_read_mode must be 'snapshot' or 'live'.")
        if self.height_read_mode == "live" and (
            self.update_terrain_heights_every != "step" or self.update_period != 0.0
        ):
            raise ValueError("Live height queries require step terrain refresh and update_period=0.")
