from __future__ import annotations

import agx
import agxCollide
import numpy as np

from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

LEFT_FOOT_BODY = "left_ankle_link"
RIGHT_FOOT_BODY = "right_ankle_link"


def _vec3_to_numpy(vec: agx.Vec3) -> np.ndarray:
    """Convert an AGX Vec3 into a NumPy array."""
    return np.array([vec.x(), vec.y(), vec.z()], dtype=np.float32)


def signed_contact_force_on_body(env: ManagerBasedEnv, rb: agx.RigidBody | None) -> np.ndarray:
    """Return the net signed contact force acting on one rigid body."""
    total_force = np.zeros(3, dtype=np.float32)

    if rb is None:
        return total_force

    contacts = agxCollide.GeometryContactPtrVector()
    env.sim.getSpace().getGeometryContacts(contacts, rb)

    rb_name = rb.getName()

    for contact in contacts:
        rb0 = contact.geometry(0).getRigidBody()
        rb1 = contact.geometry(1).getRigidBody()

        sign = None
        if rb0 and rb0.getName() == rb_name:
            sign = 1.0
        elif rb1 and rb1.getName() == rb_name:
            sign = -1.0
        else:
            continue

        for point in contact.points():
            force = _vec3_to_numpy(point.getNormalForce()) + _vec3_to_numpy(point.getTangentialForce())
            total_force += sign * force

    return total_force


def foot_bodies(robot: Articulation) -> tuple[agx.RigidBody, agx.RigidBody]:
    """Return Unitree H1 foot bodies through the generic articulation API."""
    return robot.get_rigid_body(LEFT_FOOT_BODY), robot.get_rigid_body(RIGHT_FOOT_BODY)


def get_contact_cache(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> dict:
    """Cache contact-force queries once per policy step."""
    cache_step = getattr(env, "_contact_cache_step", None)
    cache_asset = getattr(env, "_contact_cache_asset", None)

    if (
        cache_step == getattr(env, "_sim_step_count", None)
        and cache_asset == robot_cfg.name
        and hasattr(env, "_contact_cache")
    ):
        return env._contact_cache

    robot: Articulation = env.scene.assets[robot_cfg.name]

    body_forces: dict[str, np.ndarray] = {}
    body_force_norms: dict[str, float] = {}

    for rb in robot._bodies:
        force = signed_contact_force_on_body(env, rb)
        body_forces[rb.getName()] = force
        body_force_norms[rb.getName()] = float(np.linalg.norm(force))

    left_foot_body, right_foot_body = foot_bodies(robot)
    left_force = body_forces.get(left_foot_body.getName(), np.zeros(3, dtype=np.float32))
    right_force = body_forces.get(right_foot_body.getName(), np.zeros(3, dtype=np.float32))

    cache = {
        "step": getattr(env, "_sim_step_count", None),
        "body_forces": body_forces,
        "body_force_norms": body_force_norms,
        "foot_forces": np.stack([left_force, right_force], axis=0),
    }

    env._contact_cache = cache
    env._contact_cache_step = cache["step"]
    env._contact_cache_asset = robot_cfg.name

    return cache


def clear_contact_cache(env: ManagerBasedEnv) -> None:
    """Discard cached contact forces after a scene reset changes body state."""
    for attribute in ("_contact_cache", "_contact_cache_step", "_contact_cache_asset"):
        if hasattr(env, attribute):
            delattr(env, attribute)


def foot_contact_forces(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> np.ndarray:
    """Return the cached net signed contact forces on the two feet."""
    return get_contact_cache(env, robot_cfg)["foot_forces"]


def body_contact_forces(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> dict[str, np.ndarray]:
    """Return cached net signed contact forces for all robot rigid bodies."""
    return get_contact_cache(env, robot_cfg)["body_forces"]


def body_contact_force_norms(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> dict[str, float]:
    """Return cached contact-force norms for all robot rigid bodies."""
    return get_contact_cache(env, robot_cfg)["body_force_norms"]
