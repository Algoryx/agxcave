# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, cast

import agx
import torch

from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


def camera_rgb(env, camera_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return (3, H, W) float32 in [0,1] – only if depth_camera == False."""
    # Graceful handling if camera sensor is not available
    if camera_cfg.name not in env.scene.sensors:
        # Return a dummy black image with the expected camera dimensions
        dummy_img = torch.zeros((3, 240, 320), dtype=torch.float32)
        return dummy_img

    try:
        cam = env.scene.sensors[camera_cfg.name]
        img = cam.data  # (H,W,3) uint8

        # Check if we got valid image data
        if img is None or img.size == 0:
            # Return dummy image if no data yet
            dummy_img = torch.zeros((3, 240, 320), dtype=torch.float32)
            return dummy_img

        if img.ndim != 3:  # camera running in depth mode
            raise RuntimeError("requested RGB but sensor is depth-only")
        t = (
            torch.from_numpy(img).permute(2, 0, 1).to(dtype=torch.float32)  # (3,H,W)
            / 255.0
        )
        return t
    except Exception as e:
        # If anything goes wrong with camera, return dummy image
        print(f"Camera error: {e}, returning dummy image")
        dummy_img = torch.zeros((3, 240, 320), dtype=torch.float32)
        return dummy_img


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


def height_scan(
    env, scanner_cfg: SceneEntityCfg, flatten: bool = True, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    heights = env.scene.sensors[scanner_cfg.name].data
    t = torch.from_numpy(heights)
    t = t.reshape(1, -1) if flatten else t.unsqueeze(0)
    return t.to(device=env.device, dtype=dtype)


def base_lin_vel(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    scale: float = 1.0,
) -> torch.Tensor:
    """Return reference-body linear velocity in its local frame."""
    robot = env.scene.assets[robot_cfg.name]
    assert isinstance(robot, Articulation)
    local_velocity = robot.ref_body.getFrame().transformVectorToLocal(robot.ref_body.getVelocity())
    return scale * torch.tensor([*local_velocity], device=env.device, dtype=torch.float32).unsqueeze(0)


def base_ang_vel(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    scale: float = 1.0,
) -> torch.Tensor:
    """Return reference-body angular velocity in its local frame."""
    robot = env.scene.assets[robot_cfg.name]
    assert isinstance(robot, Articulation)
    local_velocity = robot.ref_body.getFrame().transformVectorToLocal(robot.ref_body.getAngularVelocity())
    return scale * torch.tensor([*local_velocity], device=env.device, dtype=torch.float32).unsqueeze(0)


def projected_gravity(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
) -> torch.Tensor:
    """Return the unit gravity vector expressed in the reference-body frame."""
    robot = env.scene.assets[robot_cfg.name]
    assert isinstance(robot, Articulation)
    gravity_local = robot.ref_body.getFrame().transformVectorToLocal(agx.Vec3(0.0, 0.0, -1.0))
    return torch.tensor([*gravity_local], device=env.device, dtype=torch.float32).unsqueeze(0)


def signal_values(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, signal_names: list[str]) -> torch.Tensor:
    asset = env.scene.assets[asset_cfg.name]
    assert isinstance(asset, Articulation)
    values = asset.joint_interface.signals.get_outputs(*signal_names)

    # Handle case where signals are not ready yet
    if values is None:
        values = [0.0] * len(signal_names)

    # Ensure values is a list of numbers
    if not isinstance(values, (list, tuple)):
        values = [0.0] * len(signal_names)

    # Handle any None values in the list
    values = [v if v is not None else 0.0 for v in values]

    # Use cpu as device if env.device is not available yet
    device = getattr(env, "device", "cpu")
    return torch.tensor(values, device=device, dtype=torch.float32).unsqueeze(0)


def robot_joint_positions(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    joint_names: Sequence[str] | None = None,
) -> torch.Tensor:
    if isinstance(joint_names, str):
        raise TypeError(f"joint_names must be sequence of strings not {joint_names!r}")

    asset = env.scene.assets[asset_cfg.name]
    assert isinstance(asset, Articulation)
    joint_names = asset.cfg.joint_names if joint_names is None else joint_names

    positions = asset.joint_interface.positions(joint_names)
    # ensure order matches joint_names explicitly
    vals = [positions[jname] for jname in joint_names]

    return torch.tensor(vals, device=env.device, dtype=torch.float32).unsqueeze(0)


def robot_joint_velocities(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    joint_names: Sequence[str],
) -> torch.Tensor:
    if isinstance(joint_names, str):
        raise TypeError(f"joint_names must be sequence of strings not {joint_names!r}")

    asset = env.scene.assets[asset_cfg.name]
    assert isinstance(asset, Articulation)

    velocities = asset.joint_interface.velocities(joint_names)
    # ensure order matches joint_names explicitly
    vals = [velocities[jname] for jname in joint_names]

    return torch.tensor(vals, device=env.device, dtype=torch.float32).unsqueeze(0)


def joint_pos_rel(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    joint_names: Sequence[str] | None = None,
) -> torch.Tensor:
    if isinstance(joint_names, str):
        raise TypeError(f"joint_names must be sequence of strings not {joint_names!r}")

    asset = env.scene.assets[asset_cfg.name]
    assert isinstance(asset, Articulation)

    joint_names = asset.cfg.joint_names if joint_names is None else joint_names
    positions = asset.joint_interface.positions(joint_names)
    default_positions = asset.cfg.init_state.joint_pos or {}
    vals = [positions[jname] - default_positions.get(jname, 0.0) for jname in joint_names]

    return torch.tensor(vals, device=env.device, dtype=torch.float32).unsqueeze(0)


def joint_vel_rel(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    joint_names: Sequence[str] | None = None,
) -> torch.Tensor:
    if isinstance(joint_names, str):
        raise TypeError(f"joint_names must be sequence of strings not {joint_names!r}")

    asset = env.scene.assets[asset_cfg.name]
    assert isinstance(asset, Articulation)

    joint_names = asset.cfg.joint_names if joint_names is None else joint_names
    velocities = asset.joint_interface.velocities(joint_names)
    default_velocities = asset.cfg.init_state.joint_vel or {}
    vals = [velocities[jname] - default_velocities.get(jname, 0.0) for jname in joint_names]

    return torch.tensor(vals, device=env.device, dtype=torch.float32).unsqueeze(0)


def joint_effort_norm(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    joint_names: Sequence[str] | None = None,
    clamp: bool = False,
) -> torch.Tensor:
    """
    Forces/Torques in the joints normalized by max/min effort.
    """
    if isinstance(joint_names, str):
        raise TypeError(f"joint_names must be sequence of strings not {joint_names!r}")

    robot = env.scene.assets[asset_cfg.name]
    assert isinstance(robot, Articulation)

    joint_names = robot.cfg.joint_names if joint_names is None else joint_names
    ji = robot.joint_interface

    efforts = ji.joint_efforts(joint_names)
    limits = ji.joint_effort_limits(joint_names)

    n_forces: list[float] = []
    for jname in joint_names:
        effort = efforts[jname]
        lo, hi = limits[jname]
        denom = lo if effort < 0.0 else hi
        n_forces.append(effort / denom)

    t = torch.tensor(n_forces, device=env.device, dtype=torch.float32).unsqueeze(0)
    return t.clamp_(-1.0, 1.0) if clamp else t


def robot_ypr(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg) -> torch.Tensor:
    # TODO: The imu should also be a dedicated sensor.
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    ypr = robot.imu.get_ypr()
    return torch.tensor(ypr, device=env.device).unsqueeze(0)


def robot_pitch_from_ypr(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg) -> torch.Tensor:
    # TODO: Use function robot_yrp
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    _, pitch, _ = robot.imu.get_ypr()
    return torch.tensor([pitch], device=env.device).unsqueeze(0)


def robot_yaw_from_ypr(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg) -> torch.Tensor:
    # TODO: Use function robot_yrp
    robot = cast(KomatsuExcavator, env.scene.assets[robot_cfg.name])
    yaw, _, _ = robot.imu.get_ypr()
    return torch.tensor([yaw], device=env.device).unsqueeze(0)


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


def get_parameter(
    env,
    parameter_name,
    dtype: torch.dtype = torch.float32,
    fill=None,
) -> torch.Tensor:
    value = getattr(env, parameter_name, None)

    if value is None:
        if fill is None:
            raise AttributeError(f"Env. has no parameter '{parameter_name}'.")
        else:
            value = fill

    return torch.tensor([value], device=env.device).unsqueeze(0)


def dummy_observation(env: ManagerBasedEnv) -> torch.Tensor:
    return torch.tensor([1.0], device=env.device).unsqueeze(0)
