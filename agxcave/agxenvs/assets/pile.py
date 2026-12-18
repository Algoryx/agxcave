from __future__ import annotations

import logging
from copy import deepcopy
from typing import TYPE_CHECKING

import agx
import agxCollide
import numpy as np

from agxcave.agxenvs.utils.agx_math import quat_from
from .rigid_body_collection import RigidBodyCollection

if TYPE_CHECKING:
    from .pile_cfg import PileCfg
    from .rigid_body import RigidBody
    from .rigid_body_cfg import RigidBodyCfg

logger = logging.getLogger(__name__)


class _PlacementError(RuntimeError):
    """All attempts to arrange the pile within the overlap tolerance failed."""


def _intersects(
    candidate: list[agxCollide.Geometry], placed: list[agxCollide.Geometry], penetration_tolerance: float
) -> bool:
    for geometry in candidate:
        bounds = geometry.getBoundingVolume()
        for other in placed:
            other_bounds = other.getBoundingVolume()
            if bounds is not None and other_bounds is not None and not bounds.hasOverlap(other_bounds):
                continue
            if not geometry.canCollide(other):
                continue
            contact = agxCollide.GeometryCollider.calculateContacts(geometry, other)
            if any(point.getDepth() > penetration_tolerance for point in contact.points()):
                return True
    return False


class Pile(RigidBodyCollection):
    """Spawn rigid bodies around a common local origin within the configured overlap tolerance."""

    cfg: PileCfg

    def _initialize_impl(self) -> None:
        self.cfg.validate()
        self.cfg.rigid_bodies = self._build_object_cfgs()
        super()._initialize_impl()
        # OpenPLX collision shapes are available only after constructing the bodies.
        try:
            self._place_objects()
            for name, asset in self.assets.items():
                asset.save_spawn_pose()
                self.cfg.rigid_bodies[name] = asset.cfg.copy()
        except Exception:
            self.sim.remove(self._assembly)
            raise

    def _build_object_cfgs(self) -> dict[str, RigidBodyCfg]:
        """Build a named copy of the template for each object."""
        object_cfgs = {}
        prefix = self.cfg.object_cfg.name or "object"

        for index in range(self.cfg.num_objects):
            object_cfg = deepcopy(self.cfg.object_cfg)
            object_cfg.name = f"{prefix}_{index:03d}"
            object_cfgs[object_cfg.name] = object_cfg

        return object_cfgs

    def reset(self) -> None:
        """Reset each object and sample a new arrangement for the next episode."""
        for asset in self.assets.values():
            asset.reset()
        try:
            self._place_objects()
        except Exception as error:
            for asset in self.assets.values():
                asset.reset()
            if self.cfg.fail_on_reset_overlap or not isinstance(error, _PlacementError):
                raise
            logger.warning("%s Restored the initial pile arrangement for this episode.", error)

    def _place_objects(self) -> None:
        for _ in range(self.cfg.max_arrangements):
            placed: list[agxCollide.Geometry] = []
            for asset in self.assets.values():
                if not self._try_place_object(asset, placed):
                    # Earlier placements may have blocked every remaining location.
                    break
            else:
                return

        name = self.cfg.name or self.cfg.object_cfg.name or "unnamed"
        raise _PlacementError(
            f"Could not place {self.cfg.num_objects} bodies in pile {name!r} "
            f"without overlap after {self.cfg.max_arrangements} arrangements "
            f"({self.cfg.max_placement_attempts} attempts per body). "
            "Widen position_bounds, increase sigma_pos, or reduce num_objects."
        )

    def _try_place_object(self, asset: RigidBody, placed: list[agxCollide.Geometry]) -> bool:
        candidate = [g for g in asset.body.getGeometries() if g.isEnabled() and g.getEnableCollisions()]
        for _ in range(self.cfg.max_placement_attempts):
            asset.set_root_pose(*self._sample_pose())
            # The simulation has not stepped since the pose changed.
            for geometry in candidate:
                geometry.updateBoundingVolume()
            if not _intersects(candidate, placed, self.cfg.penetration_tolerance):
                placed.extend(candidate)
                return True
        return False

    def _sample_pose(self) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        """Sample one object pose in world coordinates from pile-local inputs."""

        base_position = agx.Vec3(*self.cfg.init_state.pos)
        frame_rotation = agx.Quat(*self.cfg.init_state.rot)
        object_rotation = agx.Quat(*self.cfg.object_rot)

        # Sample and optionally clip the body origin in the pile's local box.
        local_position = np.random.normal(0.0, self.cfg.sigma_pos)
        if self.cfg.position_bounds is not None:
            lower, upper = np.asarray(self.cfg.position_bounds, dtype=float).T
            local_position = np.clip(local_position, lower, upper)

        # Sample roll, pitch, yaw variation around the nominal object rotation.
        local_rotation = quat_from(*np.random.normal(0.0, self.cfg.sigma_rot))
        # Rotate the local position with the pile frame and translate it to world space.
        position = base_position + frame_rotation * agx.Vec3(*local_position)
        # Combine the pile frame, nominal object orientation, and sampled variation.
        rotation = frame_rotation * object_rotation * local_rotation
        return (
            (position.x(), position.y(), position.z()),
            (rotation.x(), rotation.y(), rotation.z(), rotation.w()),
        )
