# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

import torch
from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg


def camera_rgb(env, camera_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return (1 , 3 , H , W)  float32  in [0,1]  – only if depth_camera == False."""
    cam = env.scene.assets[camera_cfg.name]
    img = cam.data  # (H,W,3) uint8
    if img.ndim != 3:  # camera running in depth mode
        raise RuntimeError("requested RGB but sensor is depth-only")
    t = (
        torch.from_numpy(img).permute(2, 0, 1).to(dtype=torch.float32)  # (3,H,W)
        / 255.0
    )
    return t


def camera_depth(env, camera_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return (1 , 1 , H , W)  float32  depth (meters)."""
    cam = env.scene.assets[camera_cfg.name]
    depth = cam.data
    if depth.shape[-1] != 1:  # camera running in RGB mode
        raise RuntimeError("requested depth but sensor is RGB-only")
    t = (
        torch.from_numpy(depth)
        .permute(2, 0, 1)  # (1,H,W)
        .to(dtype=torch.float32)
    )
    return t

def signal_values(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, signal_names: list[str]
) -> torch.Tensor:
    asset = env.scene.assets[asset_cfg.name]
    values = asset.signals.get_outputs(*signal_names)
    return torch.tensor(values, device=env.device).unsqueeze(0)


def robot_ypr(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg) -> torch.Tensor:
    # TODO: The imu should also be a dedicated sensor.
    robot = env.scene.assets[robot_cfg.name]
    ypr = robot.imu.get_ypr()
    return torch.tensor(ypr, device=env.device).unsqueeze(0)  


def robot_pitch_from_ypr(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg) -> torch.Tensor:
    # TODO: Use function robot_yrp
    robot = env.scene.assets[robot_cfg.name]
    _, pitch, _ = robot.imu.get_ypr()
    return torch.tensor([pitch], device=env.device).unsqueeze(0)


def robot_yaw_from_ypr(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg) -> torch.Tensor:
    # TODO: Use function robot_yrp
    robot = env.scene.assets[robot_cfg.name]
    yaw, _, _ = robot.imu.get_ypr()
    return torch.tensor([yaw], device=env.device).unsqueeze(0)

def target_pos_ee(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    body_cfg: SceneEntityCfg = SceneEntityCfg(name="target"),
) -> torch.Tensor:

    # TODO: Make the ObserverFrame into a scene.sensor to avoid trying to access attributes
    # that do not exist in AssetBase.
    # Then we can do scene.sensors[sensor_cfg.name]
    # However, for now this works.

    robot = env.scene.assets[robot_cfg.name]
    tool_tip = robot.tool.tool_tip

    body = env.scene.assets[body_cfg.name]
    body_pos_w = body.get_position()

    pos_rel_tool_tip = tool_tip.transformPointToLocal(body_pos_w)

    return torch.tensor(list(pos_rel_tool_tip), device=env.device).unsqueeze(0)


def ee_lin_pos_c(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
) -> torch.Tensor:
    """
    End-effector linear position expressed in the cabin frame.
    Returns [x, y, z] in cabin coordinates.
    """
    robot = env.scene.assets[robot_cfg.name]
    ee_pos_c = robot.imu.transform_point_to_local(robot.tool.tool_tip.getPosition())

    return torch.tensor(ee_pos_c, device=env.device).unsqueeze(0)


def ee_lin_vel_c(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
) -> torch.Tensor:
    """
    End-effector linear velocity expressed in the cabin frame.
    Returns [vx, vy, vz] in cabin coordinates.
    """
    robot = env.scene.assets[robot_cfg.name]
    ee_vel_c = robot.imu.transform_vector_to_local(robot.tool.tool_tip.getVelocity())

    return torch.tensor(ee_vel_c, device=env.device).unsqueeze(0) 


def joint_effort_norm(
        env: ManagerBasedEnv,
        joint_motor_names: list[str],
        clamp: bool = False,
) -> torch.Tensor:
    """
    Forces/Torques in the joints normalized by max/min effort.
    """
    n_forces = []
    for name in joint_motor_names:
        c1d = env.sim.getConstraint1DOF(name)  # type: ignore
        if c1d is None:
            raise ValueError(f"Joint '{name}' is not a 1-DOF constraint or was not found.")

        jm = c1d.getMotor1D()  # type: ignore
        force = jm.getCurrentForce()

        force_range = jm.getForceRange()
        lo, hi = force_range.lower(), force_range.upper()
        n_forces.append(force / lo if force < 0 else force / hi)

    t = torch.tensor(n_forces, device=env.device).unsqueeze(0)
    return t.clamp_(-1.0, 1.0) if clamp else t  


"""
Actions.
"""
def last_action(env: ManagerBasedEnv, action_name: str | None = None) -> torch.Tensor:
    """The last input action to the environment.

    The name of the action term for which the action is required. If None, the
    entire action tensor is returned.
    """
    if action_name is None:
        action = env.action_manager.action
    else:
        action = env.action_manager.get_term(action_name).raw_actions
    return action.to(env.device).unsqueeze(0)


"""
Rewards.
"""

def generated_commands(env, command_name: str) -> torch.Tensor:
    """Returns the generated command from command term in the command manager with the given name."""

    cmd = env.command_manager.get_command(command_name)
    return cmd.to(env.device).unsqueeze(0)
