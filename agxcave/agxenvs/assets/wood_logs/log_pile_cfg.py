from __future__ import annotations

from typing import Sequence

import numpy as np

from agxcave.agxenvs.assets import RigidBodyCollectionCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import ContactMaterialParametersCfg
from agxcave.agxenvs.utils.configclass import configclass

from .log_pile import LogPile
from .wood_log import Log
from .wood_log_cfg import WoodLogCfg


@configclass
class LogPileCfg(RigidBodyCollectionCfg):
    """Configure a log pile from a template ``wood_log_cfg`` or named ``rigid_bodies``.

    Explicit bodies override ``num_logs`` and preserve insertion order.
    Configured poses are reapplied relative to the pile on reset;
    logs without poses use randomized stacking.
    """

    class_type: type = LogPile

    wood_log_cfg: WoodLogCfg | None = None
    """Template for generated logs; mutually exclusive with ``rigid_bodies``."""
    num_logs: int = 3
    """Number of template-generated logs; ignored when ``rigid_bodies`` is non-empty."""

    rigid_bodies: dict[str, WoodLogCfg] = {}
    """Named log configurations; overrides ``num_logs`` and is mutually exclusive with ``wood_log_cfg``."""

    yaw: float = 0.5 * np.pi
    """Pile frame's rotation about world Z, in radians."""
    position: Sequence[float] = (-1.0, -4.0, 0.0)
    """Pile frame's world origin, in metres."""

    sigma_pos: float = 0.0
    """Maximum uniform X/Y displacement in metres for logs without a pose."""
    sigma_rot: float = 0.0
    """Maximum uniform yaw deviation in radians for logs without a pose."""

    seed: int | None = None
    """Seed repeatable geometry and placement; None uses fresh entropy, and resets advance the random stream."""

    def validate(self) -> None:
        if self.seed is not None and (not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0):
            raise ValueError("LogPileCfg.seed must be a non-negative integer or None.")
        for name, value in (("sigma_pos", self.sigma_pos), ("sigma_rot", self.sigma_rot)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"LogPileCfg.{name} must be finite and non-negative.")
        if self.rigid_bodies:
            self._validate_explicit_logs()
        else:
            self._validate_template_logs()

    def _validate_explicit_logs(self) -> None:
        if self.wood_log_cfg is not None:
            raise ValueError("LogPileCfg.rigid_bodies cannot be combined with wood_log_cfg.")
        for log_cfg in self.rigid_bodies.values():
            if not isinstance(log_cfg, WoodLogCfg):
                raise ValueError("LogPileCfg.rigid_bodies entries must be WoodLogCfg objects.")
            if not isinstance(log_cfg.class_type, type) or not issubclass(log_cfg.class_type, Log):
                raise ValueError("LogPileCfg.rigid_bodies entries must construct Log objects.")
            log_cfg.validate()

    def _validate_template_logs(self) -> None:
        if self.wood_log_cfg is None:
            raise ValueError("LogPileCfg requires wood_log_cfg or non-empty rigid_bodies.")
        self.wood_log_cfg.validate()
        if self.wood_log_cfg.pose is not None:
            raise ValueError("Use LogPileCfg.rigid_bodies to configure individual log poses.")
        if not isinstance(self.num_logs, int) or self.num_logs < 1:
            raise ValueError("LogPileCfg.num_logs must be a positive integer.")


LOG_LOG_CM_PARAMS = ContactMaterialParametersCfg(
    youngs_modulus=11e8,  # Pa
    restitution=0.0,
    friction_coefficient=1.0,
    rolling_resistance_coefficient=0.2,  # stops endless rolling
)
