from __future__ import annotations

from typing import Any, Sequence

import agx
import numpy as np

from agxcave.agxenvs.assets import RigidBodyCfg, RigidBodyCollectionCfg
from agxcave.agxenvs.scene.materials.contact_material import (
    ContactMaterialParametersCfg,
)
from agxcave.agxenvs.utils.agx_math import AgxPose
from agxcave.agxenvs.utils.agx_utils import list_to_agx_affine_matrix4x4
from agxcave.agxenvs.utils.configclass import configclass

from .log_pile import LogPile
from .wood_log import LOG_TYPES_INV, Log


@configclass
class WoodLogCfg(RigidBodyCfg):
    class_type: type = Log
    diameter: float = 0.4
    length: float = 5.5
    num_boxes: int | None = None
    """Box count for multi-square logs; None uses the log type's default."""
    color = (0.4, 0.2, 0.2)
    skew: float = 1.1
    """Cross-section scale factor for the first box of a MultiSkewLog."""
    sigma: float = 0.5
    """Maximum relative uniform diameter variation for TestLog."""
    num_segments: int = 8
    """Number of collision segments in a hexagonal or octagonal log."""
    bend_angle_sigma: float = np.pi / 160
    """Standard deviation of per-segment X/Z bend angles, in radians."""
    taper_ratio: float = 0.985
    """Diameter multiplier per segment; 1 disables taper."""
    segment_bends: tuple[tuple[float, float], ...] | None = None
    """Explicit (X, Z) angles in radians per segment; None samples them."""
    log_mesh: int | None = None
    """Legacy mesh index used by MeshLog when mesh_file is unset."""
    mesh_file: str | None = None
    """Mesh source for MeshLog; overrides log_mesh."""
    material_name = "LogMaterial"
    pose: AgxPose | None = None
    """Optional fixed pile-relative (rotation, position), reapplied on reset."""

    @classmethod
    def from_properties(
        cls,
        properties: dict[str, Any],
        *,
        pile_frame: AgxPose | None = None,
        restore_pose: bool = True,
    ) -> WoodLogCfg:
        """Decode saved log properties without creating simulation objects.

        Saved transforms are world poses. With no ``pile_frame``, the resulting
        pose is relative to the world origin: use a pile with zero position and
        yaw. Otherwise pass the pile's world (rotation, position) to convert the
        saved world pose into that pile's local coordinates.

        Set ``restore_pose=False`` to use generated pile placement instead.
        The input dictionary is not modified.
        """
        log_class = LOG_TYPES_INV[properties["log_type_int"]]
        cfg = log_class._config_from_properties(properties)
        if restore_pose:
            transform = list_to_agx_affine_matrix4x4(properties["transform"])
            # Standalone logs use init_state; pile placement uses pose below.
            position = transform.getTranslate()
            rotation = transform.getRotate()
            cfg.init_state.pos = tuple(position)
            cfg.init_state.rot = tuple(rotation)
            if pile_frame is not None:
                transform = transform * agx.AffineMatrix4x4(*pile_frame).inverse()
            cfg.pose = (transform.getRotate(), transform.getTranslate())
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.pose is not None:
            rotation, position = self.pose
            if not np.isfinite(tuple(position)).all():
                raise ValueError("WoodLogCfg.pose position must contain finite coordinates.")
            components = tuple(rotation)
            if not np.isfinite(components).all() or not np.isclose(np.linalg.norm(components), 1.0):
                raise ValueError("WoodLogCfg.pose rotation must be a finite unit quaternion.")


@configclass
class LogPileCfg(RigidBodyCollectionCfg):
    """Use a template and count, or an explicit list of individual log configs.

    ``logs`` determines the count and preserves list order. Its entries with a
    ``pose`` are placed relative to ``position`` and ``yaw`` on every reset.
    Entries without a pose use the pile's stacking and random sampling rules.
    ``sigma_pos`` and ``sigma_rot`` apply only to logs with ``pose=None``.
    Explicit poses receive no random variation.
    Template mode defaults to three logs when ``num_logs`` is omitted.
    """

    class_type: type = LogPile
    wood_log_cfg: WoodLogCfg | None = None
    """Template for generated logs; mutually exclusive with logs."""

    logs: list[WoodLogCfg] | None = None
    """Individual log configurations; the list determines count and iteration order."""
    num_logs: int | None = None
    """Number of template-generated logs; None defaults to three."""

    yaw: float = 0.5 * np.pi
    """Pile frame's rotation about world Z, in radians."""
    position: Sequence[float] = (-1.0, -4.0, 0.0)
    """Pile frame's world origin, in metres."""

    sigma_pos: float = 0.0
    """Maximum uniform X/Y displacement in metres for logs without a pose."""
    sigma_rot: float = 0.0
    """Maximum uniform yaw deviation in radians for logs without a pose."""

    def validate(self) -> None:
        if self.logs is not None:
            if self.wood_log_cfg is not None or self.num_logs is not None:
                raise ValueError("LogPileCfg.logs cannot be combined with wood_log_cfg or num_logs.")
            if not self.logs:
                raise ValueError("LogPileCfg.logs must contain at least one log configuration.")
            names = []
            for index, log_cfg in enumerate(self.logs):
                log_cfg.validate()
                names.append(log_cfg.name or f"Log_{index:05d}")
            if len(set(names)) != len(names):
                raise ValueError("LogPileCfg.logs must have unique log names.")
        else:
            if self.wood_log_cfg is None:
                raise ValueError("LogPileCfg requires wood_log_cfg or logs.")
            self.wood_log_cfg.validate()
            if self.wood_log_cfg.pose is not None:
                raise ValueError("Use LogPileCfg.logs to configure individual log poses.")
            if self.num_logs is not None and (not isinstance(self.num_logs, int) or self.num_logs < 1):
                raise ValueError("LogPileCfg.num_logs must be a positive integer.")


LOG_LOG_CM_PARAMS = ContactMaterialParametersCfg(
    youngs_modulus=11e8,  # Pa
    restitution=0.0,
    friction_coefficient=1.0,
    rolling_resistance_coefficient=0.2,  # stops endless rolling
)
