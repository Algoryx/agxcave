from __future__ import annotations

from typing import Any, Self, cast

import agx
import numpy as np

from agxcave.agxenvs.assets.rigid_body_cfg import RigidBodyCfg
from agxcave.agxenvs.utils.agx_math import AgxPose
from agxcave.agxenvs.utils.agx_utils import list_to_agx_affine_matrix4x4
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass

from .wood_log import (
    LOG_TYPES_INV,
    CylinderLog,
    HexagonalLog,
    Log,
    MeshLog,
    MultiSkewLog,
    MultiSquareLog,
    OctagonalLog,
    SquareLog,
    TestLog,
)


@configclass
class CompositeGeometryCfg(ConfigBase):
    """Optional segmentation, bending and stepped taper for procedural logs."""

    enabled: bool = True
    """Enable segmented geometry; False creates a straight log."""

    num_segments: int = 8
    """Number of collision segments along the log."""
    bend_angle_sigma: float = np.pi / 160
    """Standard deviation of per-segment X/Z bend angles, in radians."""
    taper_ratio: float = 0.985
    """Diameter multiplier per segment; 1 disables taper."""
    segment_bends: tuple[tuple[float, float], ...] | None = None
    """Explicit (X, Z) angles in radians per segment; None samples them."""

    def validate(self) -> None:
        if not self.enabled:
            return
        if not isinstance(self.num_segments, int) or self.num_segments < 1:
            raise ValueError("Composite logs require num_segments to be at least 1.")
        if not np.isfinite(self.bend_angle_sigma) or self.bend_angle_sigma < 0.0:
            raise ValueError("Composite logs require a non-negative bend_angle_sigma.")
        if not 0.0 < self.taper_ratio <= 1.0:
            raise ValueError("Composite logs require taper_ratio in the interval (0, 1].")
        if self.segment_bends is not None:
            bends = np.asarray(self.segment_bends, dtype=float)
            if bends.shape != (self.num_segments, 2) or not np.isfinite(bends).all():
                raise ValueError("segment_bends must contain one finite (X, Z) angle pair per segment.")


@configclass
class WoodLogCfg(RigidBodyCfg):
    """Common geometry, appearance and placement settings for wood logs."""

    class_type: type[Log] = Log
    diameter: float = 0.4
    length: float = 5.5
    color = (0.4, 0.2, 0.2)
    material_name = "LogMaterial"
    composite: CompositeGeometryCfg = CompositeGeometryCfg(enabled=False)
    """Segmented geometry settings; disabled by default. MeshLogCfg requires disabled geometry."""
    pose: tuple[tuple[float, float, float, float], tuple[float, float, float]] | None = None
    """Optional pile-relative ((qx, qy, qz, qw), (x, y, z)), reapplied on reset."""

    @classmethod
    def from_properties(
        cls,
        properties: dict[str, Any],
        *,
        pile_frame: AgxPose | None = None,
        restore_pose: bool = True,
    ) -> WoodLogCfg:
        """Decode saved log properties without creating simulation objects.

        Saved transforms are world poses. With no ``pile_frame``, use a pile
        with zero position and yaw. Otherwise pass its world (rotation, position)
        to convert the saved pose into pile-local coordinates. Standalone logs
        receive the saved world pose through ``init_state``.

        ``restore_pose=False`` selects generated placement. The recorded log type
        determines the concrete config subclass. The input is not modified.
        """
        cfg_type = LOG_CFG_TYPES[LOG_TYPES_INV[properties["log_type_int"]]]
        if not issubclass(cfg_type, cls):
            raise ValueError(f"Recorded config type {cfg_type.__name__} is not a subclass of {cls.__name__}.")
        cfg = cfg_type._from_properties(properties)
        if restore_pose:
            transform = list_to_agx_affine_matrix4x4(properties["transform"])
            position = transform.getTranslate()
            rotation = transform.getRotate()
            cfg.init_state.pos = cast(tuple[float, float, float], tuple(position))
            cfg.init_state.rot = cast(tuple[float, float, float, float], tuple(rotation))
            if pile_frame is not None:
                transform = transform * agx.AffineMatrix4x4(*pile_frame).inverse()
            rotation = transform.getRotate()
            position = transform.getTranslate()
            cfg.pose = (
                cast(tuple[float, float, float, float], tuple(rotation)),
                cast(tuple[float, float, float], tuple(position)),
            )
        cfg.validate()
        return cfg

    @classmethod
    def _from_properties(cls, properties: dict[str, Any]) -> Self:
        red, green, blue = properties["color"]
        cfg = cls(
            diameter=properties["diameter"],
            length=properties["length"],
            color=(float(red), float(green), float(blue)),
        )
        if "composite" in properties:
            raw = properties["composite"]
            if raw is not None:
                cfg.composite = CompositeGeometryCfg(
                    enabled=raw.get("enabled", True),
                    num_segments=raw["num_segments"],
                    bend_angle_sigma=raw["bend_angle_sigma"],
                    taper_ratio=raw["taper_ratio"],
                    segment_bends=(
                        tuple(tuple(pair) for pair in raw["segment_bends"])
                        if raw["segment_bends"] is not None
                        else None
                    ),
                )
        elif "num_segments" in properties:
            # Earlier versioned records stored composite settings at the top level.
            cfg.composite = CompositeGeometryCfg(
                enabled=True,
                num_segments=properties["num_segments"],
                bend_angle_sigma=properties["bend_angle_sigma"],
                taper_ratio=properties["taper_ratio"],
                segment_bends=tuple(tuple(pair) for pair in properties["segment_bends"]),
            )
        return cfg

    def validate(self) -> None:
        if self.pose is not None:
            rotation, position = self.pose
            if np.shape(position) != (3,) or not np.isfinite(position).all():
                raise ValueError("WoodLogCfg.pose position must contain three finite coordinates.")
            if (
                np.shape(rotation) != (4,)
                or not np.isfinite(rotation).all()
                or not np.isclose(np.linalg.norm(rotation), 1.0)
            ):
                raise ValueError("WoodLogCfg.pose rotation must be a finite unit quaternion.")
        self.composite.validate()


@configclass
class CylinderLogCfg(WoodLogCfg):
    """Configuration for a cylindrical log."""

    class_type: type[Log] = CylinderLog


@configclass
class SquareLogCfg(WoodLogCfg):
    """Configuration for a log with a square cross-section."""

    class_type: type[Log] = SquareLog


@configclass
class MultiSquareLogCfg(WoodLogCfg):
    """Configuration for a log assembled from rotated square boxes."""

    class_type: type[Log] = MultiSquareLog
    num_boxes: int = 3
    """Number of overlapping collision boxes."""

    @classmethod
    def _from_properties(cls, properties: dict[str, Any]) -> Self:
        cfg = super()._from_properties(properties)
        cfg.num_boxes = properties.get("num_boxes", cfg.num_boxes)
        return cfg

    def validate(self) -> None:
        super().validate()
        if not isinstance(self.num_boxes, int) or self.num_boxes < 1:
            raise ValueError("MultiSquareLogCfg.num_boxes must be a positive integer.")


@configclass
class MultiSkewLogCfg(WoodLogCfg):
    """Configuration for a log assembled from two differently sized boxes."""

    class_type: type[Log] = MultiSkewLog
    num_boxes: int = 2
    """Number of collision boxes, either one or two."""
    skew: float = 1.1
    """Cross-section scale factor for the first box."""

    @classmethod
    def _from_properties(cls, properties: dict[str, Any]) -> Self:
        cfg = super()._from_properties(properties)
        cfg.num_boxes = properties.get("num_boxes", cfg.num_boxes)
        cfg.skew = properties.get("skew", cfg.skew)
        return cfg

    def validate(self) -> None:
        super().validate()
        if not isinstance(self.num_boxes, int) or not 1 <= self.num_boxes <= 2:
            raise ValueError("MultiSkewLogCfg.num_boxes must be one or two.")


@configclass
class HexagonalLogCfg(WoodLogCfg):
    """Configuration for a log with a hexagonal cross-section."""

    class_type: type[Log] = HexagonalLog


@configclass
class OctagonalLogCfg(WoodLogCfg):
    """Configuration for a log with an octagonal cross-section."""

    class_type: type[Log] = OctagonalLog


@configclass
class MeshLogCfg(WoodLogCfg):
    """Configuration for a log loaded from a mesh."""

    def validate(self) -> None:
        if self.composite.enabled:
            raise ValueError("MeshLogCfg does not support composite geometry.")
        super().validate()

    class_type: type[Log] = MeshLog
    log_mesh: int | None = None
    """Legacy mesh index used when mesh_file is unset."""
    mesh_file: str | None = None
    """Mesh source; overrides log_mesh."""

    @classmethod
    def _from_properties(cls, properties: dict[str, Any]) -> Self:
        cfg = super()._from_properties(properties)
        cfg.log_mesh = properties.get("log_mesh")
        cfg.mesh_file = properties.get("mesh_file")
        return cfg


@configclass
class TestLogCfg(WoodLogCfg):
    """Configuration for a square log with randomized diameter."""

    class_type: type[Log] = TestLog
    sigma: float = 0.5
    """Maximum relative uniform diameter variation."""

    @classmethod
    def _from_properties(cls, properties: dict[str, Any]) -> Self:
        cfg = super()._from_properties(properties)
        # The recorded diameter has already been sampled.
        cfg.sigma = 0.0
        return cfg


LOG_CFG_TYPES: dict[type[Log], type[WoodLogCfg]] = {
    CylinderLog: CylinderLogCfg,
    SquareLog: SquareLogCfg,
    MultiSquareLog: MultiSquareLogCfg,
    MultiSkewLog: MultiSkewLogCfg,
    HexagonalLog: HexagonalLogCfg,
    OctagonalLog: OctagonalLogCfg,
    MeshLog: MeshLogCfg,
    TestLog: TestLogCfg,
}
