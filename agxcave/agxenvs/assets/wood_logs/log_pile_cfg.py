from __future__ import annotations

from typing import Sequence

import numpy as np

from agxcave.agxenvs.assets import RigidBodyCollectionCfg
from agxcave.agxenvs.scene.materials.contact_material import ContactMaterialParametersCfg
from agxcave.agxenvs.utils.configclass import configclass

from .log_pile import LogPile
from .wood_log import Log
from .wood_log_cfg import WoodLogCfg


@configclass
class LogPileCfg(RigidBodyCollectionCfg):
    """Use a template and count, or named individual log configs.

    Inherited ``rigid_bodies`` determines the count and preserves insertion order.
    Mapping keys identify assets; an entry's optional name overrides its body name,
    following :class:`RigidBodyCollectionCfg`. Entries with a
    ``pose`` are placed relative to ``position`` and ``yaw`` on every reset.
    Entries without a pose use the pile's stacking and random sampling rules.
    ``sigma_pos`` and ``sigma_rot`` apply only to logs with ``pose=None``.
    Explicit poses receive no random variation.
    Template mode defaults to three logs when ``num_logs`` is omitted.

    Define the pile mode, explicit mapping keys, and concrete log config types in
    Python. Hydra and saved-environment loading update existing config objects;
    they do not reconstruct concrete configs for new mapping entries. Saved log
    properties can populate this mapping using ``WoodLogCfg.from_properties()``.

    For example, ``rigid_bodies={"short": CylinderLogCfg(length=2.0),
    "long": HexagonalLogCfg(length=5.0)}`` selects two individually configured
    logs. Use ``wood_log_cfg=CylinderLogCfg(), num_logs=3`` instead to generate
    three logs from one template.
    """

    class_type: type = LogPile
    wood_log_cfg: WoodLogCfg | None = None
    """Template for generated logs; mutually exclusive with rigid_bodies."""
    num_logs: int | None = None
    """Number of template-generated logs; None defaults to three."""

    rigid_bodies: dict[str, WoodLogCfg] = {}
    """Named log configurations; mutually exclusive with template/count settings."""

    yaw: float = 0.5 * np.pi
    """Pile frame's rotation about world Z, in radians."""
    position: Sequence[float] = (-1.0, -4.0, 0.0)
    """Pile frame's world origin, in metres."""

    sigma_pos: float = 0.0
    """Maximum uniform X/Y displacement in metres for logs without a pose."""
    sigma_rot: float = 0.0
    """Maximum uniform yaw deviation in radians for logs without a pose."""

    def validate(self) -> None:
        if self.rigid_bodies:
            if self.wood_log_cfg is not None or self.num_logs is not None:
                raise ValueError("LogPileCfg.rigid_bodies cannot be combined with wood_log_cfg or num_logs.")
            for log_cfg in self.rigid_bodies.values():
                if not isinstance(log_cfg, WoodLogCfg):
                    raise ValueError("LogPileCfg.rigid_bodies entries must be WoodLogCfg objects.")
                if not isinstance(log_cfg.class_type, type) or not issubclass(log_cfg.class_type, Log):
                    raise ValueError("LogPileCfg.rigid_bodies entries must construct Log objects.")
                log_cfg.validate()
        else:
            if self.wood_log_cfg is None:
                raise ValueError("LogPileCfg requires wood_log_cfg or non-empty rigid_bodies.")
            self.wood_log_cfg.validate()
            if self.wood_log_cfg.pose is not None:
                raise ValueError("Use LogPileCfg.rigid_bodies to configure individual log poses.")
            if self.num_logs is not None and (not isinstance(self.num_logs, int) or self.num_logs < 1):
                raise ValueError("LogPileCfg.num_logs must be a positive integer.")


LOG_LOG_CM_PARAMS = ContactMaterialParametersCfg(
    youngs_modulus=11e8,  # Pa
    restitution=0.0,
    friction_coefficient=1.0,
    rolling_resistance_coefficient=0.2,  # stops endless rolling
)
