"""Reset placement for the H1 deformable-terrain experiment."""

from collections.abc import Sequence
from math import ceil, isfinite
from typing import cast

import agx
import agxCollide
import numpy as np

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.unitree_h1.unitree_h1 import UNITREE_H1_FOOT_BODY_NAMES
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.sensors import HeightScanner


def reset_h1_on_terrain(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg,
    height_scanner_cfg: SceneEntityCfg,
    clearance: float = 0.005,
) -> None:
    """Translate the reset pose above terrain beneath both collision foot bounds.

    Called after scene reset and before relaxation. Use a conservative world
    AABB for each colliding foot geometry, sampled at no more than one terrain
    element apart. Preserve nominal joints/orientation and the rough surface;
    this does not fit a new stance to slopes or guarantee dynamic stability.
    """
    if not isfinite(clearance) or clearance < 0.0:
        raise ValueError("H1 terrain clearance must be finite and nonnegative.")
    terrain = env.scene.terrain
    if terrain is None:
        raise ValueError("H1 terrain placement requires a terrain.")
    robot = cast(Articulation, env.scene.assets[robot_cfg.name])
    scanner = cast(HeightScanner, env.scene.sensors[height_scanner_cfg.name])
    spacing = terrain.cfg.element_size
    vertical_shift = -float("inf")
    for name in UNITREE_H1_FOOT_BODY_NAMES:
        body = robot.get_rigid_body(name)
        for geometry in cast(Sequence[agxCollide.Geometry], body.getGeometries()):
            if not geometry.getEnableCollisions():
                continue
            # Body reset changes transforms before the next collision update.
            geometry.updateBoundingVolume()
            bounds = cast(agxCollide.BoundingAABB, geometry.getBoundingVolume())
            low, high = cast(agx.Vec3, bounds.min()), cast(agx.Vec3, bounds.max())
            xs = np.linspace(low.x(), high.x(), max(2, ceil((high.x() - low.x()) / spacing) + 1))
            ys = np.linspace(low.y(), high.y(), max(2, ceil((high.y() - low.y()) / spacing) + 1))
            for x in xs:
                for y in ys:
                    ground_z = scanner.get_height_from_point(np.array([x, y], dtype=np.float64))
                    if not isfinite(ground_z):
                        raise ValueError("H1 spawn footprint lies outside the terrain or has invalid heights.")
                    vertical_shift = max(vertical_shift, ground_z + clearance - low.z())
    if not isfinite(vertical_shift):
        raise ValueError("H1 terrain placement found no colliding foot geometry.")
    position = cast(agx.Vec3, robot.assembly.getPosition())
    robot.set_root_pose(
        pos=(position.x(), position.y(), position.z() + vertical_shift),
        rot=robot.cfg.init_state.rot,
    )
    robot.set_root_velocity(lin_vel=(0.0, 0.0, 0.0), ang_vel=(0.0, 0.0, 0.0))
