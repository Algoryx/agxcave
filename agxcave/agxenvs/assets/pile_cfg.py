from __future__ import annotations

from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .pile import Pile
from .rigid_body_cfg import RigidBodyCfg
from .rigid_body_collection import RigidBodyCollection
from .rigid_body_collection_cfg import RigidBodyCollectionCfg


@configclass
class PileCfg(RigidBodyCollectionCfg):
    """Configuration for spawning copies of one rigid-body template in a pile.

    - ``init_state.pos`` is the pile-frame origin in world coordinates.
    - ``init_state.rot`` is the pile-frame orientation.
    - ``sigma_pos`` samples each object centre in the local pile frame.
    - ``position_bounds`` clips centres in a local box that rotates with the pile.
    - ``object_rot`` is the object's nominal orientation relative to the pile frame.
    - ``sigma_rot`` is roll, pitch, yaw noise in radians.
    """

    class_type: type[RigidBodyCollection] = Pile
    # Template copied to create every object in the pile.
    object_cfg: RigidBodyCfg = MISSING
    # Number of objects spawned from object_cfg.
    num_objects: int = 1
    # Local X, Y, Z position standard deviations for each object centre.
    sigma_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Local roll, pitch, yaw standard deviations in radians:
    sigma_rot: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Nominal local quaternion as (x, y, z, w).
    object_rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    # Local (min, max) bounds for X, Y, Z; samples are clipped to this box.
    position_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None

    def validate(self) -> None:
        if self.num_objects < 1:
            raise ValueError("PileCfg.num_objects must be at least 1.")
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
