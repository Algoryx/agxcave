from __future__ import annotations

from typing import TYPE_CHECKING

import agx
import numpy as np

from agxcave.agxenvs.utils.agx_math import quat_from
from .rigid_body_collection import RigidBodyCollection

if TYPE_CHECKING:
    from .pile_cfg import PileCfg
    from .rigid_body import RigidBody
    from .rigid_body_cfg import RigidBodyCfg


class Pile(RigidBodyCollection):
    """Spawn copies of a rigid-body configuration around a common local origin."""

    cfg: PileCfg
    _prototype: RigidBody | None

    def _initialize_impl(self) -> None:
        self.cfg.validate()
        # The first object is created normally and becomes the clone prototype
        self._prototype = None
        # RigidBodyCollection constructs assets from these object configs
        self.cfg.rigid_bodies = self._build_object_cfgs()
        # The parent creates the bodies by calling _create_asset for each cfg
        super()._initialize_impl()

    def _create_asset(self, cfg: RigidBodyCfg) -> RigidBody:
        """Create the first object normally and clone the remaining objects."""
        if self._prototype is None:
            self._prototype = super()._create_asset(cfg)
            return self._prototype
        # Avoid repeatedly loading identical geometry, especially from OpenPLX.
        return self._prototype.clone(cfg)

    def _build_object_cfgs(self) -> dict[str, RigidBodyCfg]:
        """Build one, initially sampled config for each object."""
        object_cfgs = {}
        prefix = self.cfg.object_cfg.name or "object"

        for index in range(self.cfg.num_objects):
            object_cfg = self.cfg.object_cfg.copy()
            object_cfg.name = f"{prefix}_{index:03d}"
            object_cfg.init_state.pos, object_cfg.init_state.rot = self._sample_pose()
            object_cfgs[object_cfg.name] = object_cfg

        return object_cfgs

    def reset(self) -> None:
        """Resample object poses and reset their velocities for the next episode."""
        for asset in self.assets.values():
            pos, rot = self._sample_pose()
            asset.set_root_pose(pos, rot)
            asset.set_root_velocity(asset.cfg.init_state.lin_vel, asset.cfg.init_state.ang_vel)

    def _sample_pose(self) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        """Sample one object pose in world coordinates from pile-local inputs."""

        base_position = agx.Vec3(*self.cfg.init_state.pos)
        frame_rotation = agx.Quat(*self.cfg.init_state.rot)
        object_rotation = agx.Quat(*self.cfg.object_rot)

        # Sample and optionally clip the object centre in the pile's local box.
        local_position = np.random.normal(0.0, self.cfg.sigma_pos)
        if self.cfg.position_bounds is not None:
            lower, upper = np.asarray(self.cfg.position_bounds, dtype=float).T
            local_position = np.clip(local_position, lower, upper)

        # Sample roll, pitch, yaw variation around the nominal object rotation.
        local_rotation = quat_from(*np.random.normal(0.0, self.cfg.sigma_rot))
        # Rotate the local position with the pile frame and translate it to world space.
        position = tuple(base_position + frame_rotation * agx.Vec3(*local_position))
        # Combine the pile frame, nominal object orientation, and sampled variation.
        rotation = tuple(frame_rotation * object_rotation * local_rotation)
        return position, rotation
