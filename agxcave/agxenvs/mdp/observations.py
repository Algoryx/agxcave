from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence, cast

import agx
import torch

from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.sensors import IdealIMU
from agxcave.agxenvs.utils.agx_math import rotation_6d_from

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


def camera_rgb_raw(env, camera_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return batched channel-first (1, 3, H, W) uint8 RGB in [0, 255]."""
    cam = env.scene.sensors[camera_cfg.name]
    img = cam.data
    if img.ndim != 3 or img.shape[-1] != 3:
        raise RuntimeError("requested RGB but sensor is depth-only")
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device=env.device, dtype=torch.uint8)


def camera_rgb(env, camera_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return batched channel-first (1, 3, H, W) float32 RGB in [0, 1]."""
    return camera_rgb_raw(env, camera_cfg).to(dtype=torch.float32) / 255.0


def camera_depth(
    env, camera_cfg: SceneEntityCfg, max_depth: float | None = None, invalid_value: float | None = None
) -> torch.Tensor:
    """Return (1, 1, H, W) float32 depth; replace nonfinite values before optional normalization.

    With max_depth, finite depths are clipped to [0, max_depth] and divided by max_depth.
    Without invalid_value, nonfinite values remain nonfinite (including during normalization).
    """
    if max_depth is not None and (not math.isfinite(max_depth) or max_depth <= 0):
        raise ValueError("max_depth must be finite and positive.")
    if invalid_value is not None and not math.isfinite(invalid_value):
        raise ValueError("invalid_value must be finite.")
    cam = env.scene.sensors[camera_cfg.name]
    depth = cam.data
    if depth.ndim != 2:
        raise RuntimeError("requested depth but sensor is RGB-only")
    result = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).to(device=env.device, dtype=torch.float32)
    if invalid_value is not None:
        result = torch.where(torch.isfinite(result), result, invalid_value)
    if max_depth is not None:
        result = torch.where(torch.isfinite(result), result.clamp(0, max_depth) / max_depth, result)
    return result


def height_scan(
    env, scanner_cfg: SceneEntityCfg, flatten: bool = True, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    heights = env.scene.sensors[scanner_cfg.name].data
    t = torch.from_numpy(heights)
    t = t.reshape(1, -1) if flatten else t.unsqueeze(0)
    return t.to(device=env.device, dtype=dtype)


def end_effector_pose_quat_in_robot_root_frame(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
) -> torch.Tensor:
    """Return ideal (1, 7) TCP pose in the robot reference-body frame as float32.

    Order is [x, y, z, qx, qy, qz, qw], with position in metres. The TCP is
    selected by ArticulationCfg.ee_frame_name.
    """
    pose = _end_effector_pose_in_robot_root_frame(env, robot_cfg)
    return torch.tensor([*pose.getTranslate(), *pose.getRotate()], dtype=torch.float32, device=env.device).unsqueeze(0)


def end_effector_pose_6d_in_robot_root_frame(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
) -> torch.Tensor:
    """Return ideal (1, 9) TCP pose in the robot reference-body frame as float32.

    Position in metres is followed by the first two rotation matrix columns,
    ordered [x, y, z, R00, R10, R20, R01, R11, R21]. The TCP is selected by
    ArticulationCfg.ee_frame_name.
    """
    pose = _end_effector_pose_in_robot_root_frame(env, robot_cfg)
    return torch.tensor(
        [*pose.getTranslate(), *rotation_6d_from(pose.getRotate())], dtype=torch.float32, device=env.device
    ).unsqueeze(0)


def base_lin_vel(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    scale: float = 1.0,
) -> torch.Tensor:
    """Return reference-body linear velocity in its local frame."""
    robot = env.scene.articulations[robot_cfg.name]
    local_velocity = robot.ref_body.getFrame().transformVectorToLocal(robot.ref_body.getVelocity())
    return scale * torch.tensor([*local_velocity], device=env.device, dtype=torch.float32).unsqueeze(0)


def base_ang_vel(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    scale: float = 1.0,
) -> torch.Tensor:
    """Return reference-body angular velocity in its local frame."""
    robot = env.scene.articulations[robot_cfg.name]
    local_velocity = robot.ref_body.getFrame().transformVectorToLocal(robot.ref_body.getAngularVelocity())
    return scale * torch.tensor([*local_velocity], device=env.device, dtype=torch.float32).unsqueeze(0)


def projected_gravity(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
) -> torch.Tensor:
    """Return the unit gravity vector expressed in the reference-body frame."""
    robot = env.scene.articulations[robot_cfg.name]
    gravity_local = robot.ref_body.getFrame().transformVectorToLocal(agx.Vec3(0.0, 0.0, -1.0))
    return torch.tensor([*gravity_local], device=env.device, dtype=torch.float32).unsqueeze(0)


def signal_values(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, signal_names: list[str]) -> torch.Tensor:
    asset = env.scene.articulations[asset_cfg.name]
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

    asset = env.scene.articulations[asset_cfg.name]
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

    asset = env.scene.articulations[asset_cfg.name]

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

    asset = env.scene.articulations[asset_cfg.name]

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

    asset = env.scene.articulations[asset_cfg.name]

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

    robot = env.scene.articulations[asset_cfg.name]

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


def imu_ypr(env: ManagerBasedEnv, imu_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return yaw, pitch, and roll from an IdealIMU."""
    imu = cast(IdealIMU, env.scene.sensors[imu_cfg.name])
    ypr = imu.data.ypr
    return torch.tensor(ypr, device=env.device).unsqueeze(0)


def imu_pitch_from_ypr(env: ManagerBasedEnv, imu_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return pitch from an IdealIMU's yaw, pitch, and roll."""
    imu = cast(IdealIMU, env.scene.sensors[imu_cfg.name])
    _, pitch, _ = imu.data.ypr
    return torch.tensor([pitch], device=env.device).unsqueeze(0)


def imu_yaw_from_ypr(env: ManagerBasedEnv, imu_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return yaw from an IdealIMU's yaw, pitch, and roll."""
    imu = cast(IdealIMU, env.scene.sensors[imu_cfg.name])
    yaw, _, _ = imu.data.ypr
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


def _end_effector_pose_in_robot_root_frame(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg) -> agx.AffineMatrix4x4:
    robot = env.scene.articulations[robot_cfg.name]
    frame_name = robot.cfg.ee_frame_name
    if frame_name is None:
        raise ValueError(f"Robot {robot_cfg.name!r} must configure ee_frame_name for end-effector observations.")
    tool = robot.get_observer_frame(frame_name)
    # AGX composes transforms using row vectors: world-to-base is applied last.
    return tool.getTransform() * robot.ref_body.getTransform().inverse()
