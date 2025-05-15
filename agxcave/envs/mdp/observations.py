# mdp.py ─ put this anywhere on Python path
from __future__ import annotations
import torch
import agx


# Helper ──────────────────────────────────────────────────────────────────────
def _to_tensor(vec: agx.Vec3, device, dtype=torch.float32):
    """agx.Vec3 ➜ 1-D torch tensor (x,y,z) on env.device"""
    return torch.tensor([vec.x(), vec.y(), vec.z()], device=device, dtype=dtype)

# ────────────────────────── OBSERVATION TERMS ───────────────────────────────
def excavator_observation(env,
                          robot_name: str = "excavator") -> torch.Tensor:
    """Full joint/actuator state returned by the Excavator agent itself."""
    obs = env.getObject(robot_name).observe()                # numpy (N,)
    return torch.as_tensor(obs, device=env.device, dtype=torch.float32)


def rock_position_in_under_carriage_body(env,
                                         robot_name:  str = "excavator",
                                         object_name: str = "rock") -> torch.Tensor:
    """Rock CM expressed in chassis (under-carriage) frame."""
    T_inv = env.getObject(robot_name).under_carriage_body.getTransform().inverse()
    p_w   = env.getObject(object_name).getTransform().getTranslation()
    p_uc  = T_inv.transformPoint(p_w)
    return _to_tensor(p_uc, env.device)


def bucket_position_in_under_carriage_body(env,
                                           robot_name: str = "excavator") -> torch.Tensor:
    """Bucket CM expressed in chassis frame."""
    robot = env.getObject(robot_name)
    T_inv = robot.under_carriage_body.getTransform().inverse()
    p_w   = robot.bucket_body.getCmPosition()
    p_uc  = T_inv.transformPoint(p_w)
    return _to_tensor(p_uc, env.device)


def euler_ang_in_under_carriage_body(env,
                                     robot_name: str = "excavator") -> torch.Tensor:
    """Chassis roll / pitch / yaw (world → chassis)."""
    eul = env.getObject(robot_name).under_carriage_body.getRotation().getAsEulerAngles()
    # Return roll-pitch (x,y) & yaw (z) just in case you ever need it.
    return _to_tensor(eul, env.device)


def target_position_in_under_carriage_body(env,
                                           robot_name:   str = "excavator",
                                           target_attr:  str = "target_position") -> torch.Tensor:
    """Current goal position expressed in chassis frame."""
    robot = env.getObject(robot_name)
    T_inv = robot.under_carriage_body.getTransform().inverse()
    p_w   = agx.Vec3(*getattr(env, target_attr))
    p_uc  = T_inv.transformPoint(p_w)
    return _to_tensor(p_uc, env.device)
