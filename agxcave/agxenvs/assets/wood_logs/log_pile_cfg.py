from __future__ import annotations

from typing import Sequence

import numpy as np

from agxcave.agxenvs.assets import RigidBodyCollectionCfg
from agxcave.agxenvs.scene.materials.contact_material import ContactMaterialParametersCfg
from agxcave.agxenvs.utils.configclass import configclass

from .log_pile import LogPile
from .wood_log_cfg import WoodLogCfg


@configclass
class LogPileCfg(RigidBodyCollectionCfg):
    """Use a template and count, or an explicit list of individual log configs.

    ``logs`` determines the count and preserves list order. Its entries with a
    ``pose`` are placed relative to ``position`` and ``yaw`` on every reset.
    Entries without a pose use the pile's stacking and random sampling rules.
    ``sigma_pos`` and ``sigma_rot`` apply only to logs with ``pose=None``.
    Explicit poses receive no random variation.
    Template mode defaults to three logs when ``num_logs`` is omitted.

    Define the pile mode, explicit list length, and concrete log config types in
    Python. Hydra and saved-environment loading update existing config objects;
    they do not reconstruct explicit lists or support changing their structure.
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
