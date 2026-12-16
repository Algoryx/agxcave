from __future__ import annotations

from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .pile import Pile
from .rigid_body_cfg import RigidBodyCfg
from .rigid_body_collection import RigidBodyCollection
from .rigid_body_collection_cfg import RigidBodyCollectionCfg


@configclass
class PileCfg(RigidBodyCollectionCfg):
    """Configuration for spawning rigid bodies sampled around a pile frame.

    ``object_cfg`` is the template configuration used to create each body, and
    ``num_objects`` controls how many bodies are created. Each body position is
    sampled in the pile's local frame using ``sigma_pos``. The optional
    ``position_bounds`` clip the body origin. Keep enough room for the rest
    of the body when placing a pile in a container.

    At creation and reset, poses that penetrate another body's enabled
    collision geometry in the pile by more than 1 micrometre are resampled.
    Orientations combine the pile frame, ``object_rot``,
    and local roll/pitch/yaw noise sampled from ``sigma_rot``. ``object_rot`` is
    an AGX quaternion stored as ``(x, y, z, w)``.

    The inherited initial state defines the pile frame:

    - ``init_state.pos`` is the pile-frame origin in world coordinates.
    - ``init_state.rot`` is the pile-frame orientation.
    """

    class_type: type[RigidBodyCollection] = Pile
    object_cfg: RigidBodyCfg = MISSING
    num_objects: int = 1
    sigma_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sigma_rot: tuple[float, float, float] = (0.0, 0.0, 0.0)
    object_rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    position_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None
    max_placement_attempts: int = 100
    """Pose samples per body before restarting the pile. After three failed arrangements,
    placement raises RuntimeError. Only collisions within this pile are checked."""

    def validate(self) -> None:
        if self.num_objects < 1:
            raise ValueError("PileCfg.num_objects must be at least 1.")
        if self.max_placement_attempts < 1:
            raise ValueError("PileCfg.max_placement_attempts must be at least 1.")
        if len(self.sigma_pos) != 3 or any(sigma < 0.0 for sigma in self.sigma_pos):
            raise ValueError("PileCfg.sigma_pos must contain three non-negative values.")
        if len(self.sigma_rot) != 3 or any(sigma < 0.0 for sigma in self.sigma_rot):
            raise ValueError("PileCfg.sigma_rot must contain three non-negative values.")
        if len(self.object_rot) != 4:
            raise ValueError("PileCfg.object_rot must contain a quaternion as (x, y, z, w).")
        if self.position_bounds is not None:
            if len(self.position_bounds) != 3 or any(len(bounds) != 2 for bounds in self.position_bounds):
                raise ValueError("PileCfg.position_bounds must contain (min, max) bounds for X, Y, and Z.")
            if any(lower > upper for lower, upper in self.position_bounds):
                raise ValueError("Each PileCfg.position_bounds minimum must be less than or equal to its maximum.")
