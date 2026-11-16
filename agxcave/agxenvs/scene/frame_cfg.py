"""Configuration for an independent world-space scene frame."""

import math

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from .frame import Frame


@configclass
class FrameCfg(ConfigBase):
    class_type: type[Frame] = Frame
    name: str = "frame"
    """Native name; scene registration replaces this with the config field name."""
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Initial world-space position in metres."""
    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    """Initial unit quaternion in AGX (x, y, z, w) order."""
    debug_vis: bool = False
    visual_scale: float = 0.8

    def validate(self) -> None:
        super().validate()
        if len(self.pos) != 3 or not all(math.isfinite(v) for v in self.pos):
            raise ValueError("FrameCfg.pos must contain three finite coordinates.")
        if len(self.rot) != 4 or not all(math.isfinite(v) for v in self.rot):
            raise ValueError("FrameCfg.rot must contain four finite quaternion components (x, y, z, w).")
        if not math.isclose(sum(v * v for v in self.rot), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("FrameCfg.rot must be a unit quaternion.")
        if not math.isfinite(self.visual_scale) or self.visual_scale <= 0.0:
            raise ValueError("FrameCfg.visual_scale must be finite and positive.")
