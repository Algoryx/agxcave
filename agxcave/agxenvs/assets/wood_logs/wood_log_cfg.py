from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Self, cast

import agx
import numpy as np

from agxcave.agxenvs.assets.rigid_body_cfg import RigidBodyCfg
from agxcave.agxenvs.relaxation_cfg import RelaxationCfg, RelaxedBodyCfg
from agxcave.agxenvs.utils.agx_math import AgxPose
from agxcave.agxenvs.utils.agx_utils import list_to_agx_affine_matrix4x4
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs.utils.dict import get_field_path_type
from agxcave.config_path_utils import deserialize_config_path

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
class SegmentedGeometryCfg(ConfigBase):
    """Configure segmentation, bending, and tapering along a log's length."""

    num_segments: int = 1
    """Number of segments; one creates a straight log and ignores bend and taper settings."""
    bend_angle_sigma: float = np.pi / 160
    """Standard deviation of per-segment X/Z bend angles, in radians."""
    taper_ratio: float = 0.985
    """Diameter multiplier per segment; 1 disables taper."""
    segment_bends: tuple[tuple[float, float], ...] | None = None
    """Explicit (X, Z) angles in radians per segment; None samples them."""

    def validate(self) -> None:
        if not isinstance(self.num_segments, int) or self.num_segments < 1:
            raise ValueError("Segmented logs require num_segments to be at least 1.")
        if self.num_segments < 2:
            return
        if not np.isfinite(self.bend_angle_sigma) or self.bend_angle_sigma < 0.0:
            raise ValueError("Segmented logs require a non-negative bend_angle_sigma.")
        if not 0.0 < self.taper_ratio <= 1.0:
            raise ValueError("Segmented logs require taper_ratio in the interval (0, 1].")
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
    """Color of the log. A configured ``texture_file`` overrides this."""
    texture_file: str | Path | None = Path(__file__).parent / "textures" / "pine_bark_diff_2k.jpg"
    """Texture path. None uses ``color`` instead."""
    normal_texture_file: str | Path | None = Path(__file__).parent / "textures" / "pine_bark_nor_gl_2k.jpg"
    """OpenGL normal map for textured bark meshes; None disables it."""
    surface_texture_file: str | Path | None = Path(__file__).parent / "textures" / "pine_bark_arm_2k.jpg"
    """Packed AO/roughness/metallic map for textured bark meshes; None disables it."""
    cut_end_texture_file_1: str | Path | None = Path(__file__).parent / "textures" / "pine_endgrain_01.png"
    """Texture file for first cut-end face of log; None uses a plain wood color."""
    cut_end_texture_file_2: str | Path | None = Path(__file__).parent / "textures" / "pine_endgrain_02.png"
    """Texture file for second cut-end face of log; None uses a plain wood color."""
    use_mesh_visual: bool = True
    """Render bark and cut-end meshes; False renders the collision geometry."""
    material_name = "LogMaterial"
    segmented_geometry: SegmentedGeometryCfg = SegmentedGeometryCfg()
    """Geometry settings; num_segments=1 creates a straight log. MeshLogCfg requires one segment."""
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
        """Build a config to recreate a log from ``Log.get_properties()``.

        Restores all saved configuration settings on the matching concrete config.
        Sampled geometry takes precedence over the original generation settings.
        By default, restores the world pose in ``init_state`` and sets ``pose``
        for fixed placement in a pile.

        Pass the target pile's world ``(rotation, position)`` as ``pile_frame``
        to express ``pose`` in that pile's coordinates. Without it, ``pose``
        uses world coordinates, suitable for a pile at zero position and yaw.
        Set ``restore_pose=False`` to retain the saved initial state and clear
        ``pose`` so the pile can generate placement. Older records without a
        configuration snapshot use defaults for settings they do not contain.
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
        cfg = cls()
        if "config" in properties:
            data = deepcopy(properties["config"])
            if data.pop("class_type") != cfg.to_dict()["class_type"]:
                raise ValueError("Saved configuration class_type does not match the recorded log type.")
            init_state = type(cfg.init_state)()
            init_state.from_dict(data.pop("init_state"))
            data["init_state"] = init_state
            relaxation = data.pop("relaxation")
            relaxation["bodies"] = tuple(RelaxedBodyCfg(**body) for body in relaxation["bodies"])
            data["relaxation"] = RelaxationCfg(**relaxation)
            data.pop("segmented_geometry")
            data.pop("pose")
            for key, value in data.items():
                path_type = get_field_path_type(cfg, key)
                if path_type is not None and value is not None:
                    data[key] = path_type(deserialize_config_path(str(value)))
            cfg = cls(**data)
        red, green, blue = properties["color"]
        cfg.diameter = properties["diameter"]
        cfg.length = properties["length"]
        cfg.color = (float(red), float(green), float(blue))
        cfg.texture_file = (
            deserialize_config_path(str(texture))
            if (texture := properties.get("texture_file", cfg.texture_file)) is not None
            else None
        )
        cfg.normal_texture_file = (
            deserialize_config_path(str(texture))
            if (texture := properties.get("normal_texture_file", cfg.normal_texture_file)) is not None
            else None
        )
        cfg.surface_texture_file = (
            deserialize_config_path(str(texture))
            if (texture := properties.get("surface_texture_file", cfg.surface_texture_file)) is not None
            else None
        )
        cfg.cut_end_texture_file_1 = (
            deserialize_config_path(str(texture))
            if (texture := properties.get("cut_end_texture_file_1", cfg.cut_end_texture_file_1)) is not None
            else None
        )
        cfg.cut_end_texture_file_2 = (
            deserialize_config_path(str(texture))
            if (texture := properties.get("cut_end_texture_file_2", cfg.cut_end_texture_file_2)) is not None
            else None
        )
        scale_x, scale_y = properties.get("texture_scale", cfg.texture_scale)
        cfg.texture_scale = (scale_x, scale_y)
        cfg.use_mesh_visual = properties.get("use_mesh_visual", cfg.use_mesh_visual)
        cfg.material_name = properties.get("material_name", cfg.material_name)
        raw = properties["segmented_geometry"]
        cfg.segmented_geometry = SegmentedGeometryCfg(
            num_segments=raw["num_segments"],
            bend_angle_sigma=raw["bend_angle_sigma"],
            taper_ratio=raw["taper_ratio"],
            segment_bends=(
                tuple(tuple(pair) for pair in raw["segment_bends"]) if raw["segment_bends"] is not None else None
            ),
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
        self.segmented_geometry.validate()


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
        super().validate()
        if self.segmented_geometry.num_segments > 1:
            raise ValueError("MeshLogCfg does not support segmented geometry.")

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
