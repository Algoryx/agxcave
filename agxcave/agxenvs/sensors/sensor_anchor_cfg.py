from typing import Literal

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass

from .sensor_anchor import SensorAnchor

sourceType = Literal["body", "observer", "world"]


@configclass
class SensorAnchorCfg(ConfigBase):
    """Config for how to anchor a sensor to the scene.

    The camera is rigidly attached to the anchor's rigid body, or to the
    world if the anchor has no rigid body. The mounting pose is determined
    at initialization.

    Subsequent changes to an observer frame's transform do not reposition
    the camera. The camera follows movements of the underlying rigid body only.
    """

    class_type: type[SensorAnchor] = SensorAnchor

    source_type: sourceType = "world"
    """What the sensor is attached to, and its pose defined relative to."""
    source_name: str | None = None
    """Required if `source_type` is "body" or "observer", else ignored."""
    sensor_offset: tuple[float, float, float] = (0, 0, 0)
    """Position relative the source as (x, y, z)."""
    sensor_rotation: tuple[float, tuple[float, float, float]] = (0, (1, 0, 0))
    """Rotation relative the source as angle-axis (angle, axis)."""

    debug_vis: bool = False
    """If True, creates a visual for the frame that the sensor attaches to."""

    def validate(self):
        if self.source_type in ("body", "observer") and not self.source_name:
            raise ValueError("source_name must be set when source_type is 'body' or 'observer'")
