import agx
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.utils.agx_math import rotation_6d_from


def object_position_in_robot_root_frame(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="cube"),
) -> torch.Tensor:
    """The position of the cube relative to the robot's base frame."""
    robot = env.scene.articulations[robot_cfg.name]
    cube = env.scene.rigid_bodies[object_cfg.name]

    cube_pos_w = cube.body.getPosition()
    base_body = robot.ref_body
    cube_pos_local = base_body.getFrame().transformPointToLocal(cube_pos_w)

    return torch.tensor(
        [cube_pos_local.x(), cube_pos_local.y(), cube_pos_local.z()],
        dtype=torch.float32,
        device=env.device,
    ).unsqueeze(0)


def object_position_in_end_effector_frame(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="cube"),
) -> torch.Tensor:
    """Return (1, 3) object position in metres, relative to the configured TCP.

    Components use the rotating TCP axes: R_tcp_world.T @ (p_object_world - p_tcp_world).
    The object position refers to its body-frame origin, not its center of mass.
    """
    pose = _object_pose_in_end_effector_frame(env, robot_cfg, object_cfg)
    return torch.tensor(tuple(pose.getTranslate()), dtype=torch.float32, device=env.device).unsqueeze(0)


def object_rotation_in_robot_root_frame(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="cube"),
) -> torch.Tensor:
    """Return object rotation in the robot root frame as a (1, 4) xyzw quaternion."""
    rotation = _object_rotation_in_robot_root_frame(env, robot_cfg, object_cfg)
    return torch.tensor(tuple(rotation), dtype=torch.float32, device=env.device).unsqueeze(0)


def object_rotation_6d_in_robot_root_frame(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="cube"),
) -> torch.Tensor:
    """Return object rotation in the robot root frame as a (1, 6) rotation representation.

    Concatenate the first two rotation matrix columns as [R00, R10, R20, R01, R11, R21].
    """
    rotation = _object_rotation_in_robot_root_frame(env, robot_cfg, object_cfg)
    return torch.tensor(rotation_6d_from(rotation), dtype=torch.float32, device=env.device).unsqueeze(0)


def object_rotation_in_end_effector_frame(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="cube"),
) -> torch.Tensor:
    """Return object rotation in the configured TCP frame as a (1, 4) xyzw quaternion."""
    rotation = _object_pose_in_end_effector_frame(env, robot_cfg, object_cfg).getRotate()
    return torch.tensor(tuple(rotation), dtype=torch.float32, device=env.device).unsqueeze(0)


def object_rotation_6d_in_end_effector_frame(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg(name="cube"),
) -> torch.Tensor:
    """Return object rotation in the configured TCP frame as a (1, 6) rotation representation.

    Concatenate the first two rotation matrix columns as [R00, R10, R20, R01, R11, R21].
    """
    rotation = _object_pose_in_end_effector_frame(env, robot_cfg, object_cfg).getRotate()
    return torch.tensor(rotation_6d_from(rotation), dtype=torch.float32, device=env.device).unsqueeze(0)


def goal_position_in_robot_root_frame(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "object_goal",
) -> torch.Tensor:
    """The position of the current goal relative to the robot's base frame."""
    robot = env.scene.articulations[robot_cfg.name]

    command = env.command_manager.get_command(command_name).float()
    goal_agx = agx.Vec3(*command.tolist())

    base_body = robot.ref_body
    goal_pos_local = base_body.getFrame().transformPointToLocal(goal_agx)

    return torch.tensor(
        [*goal_pos_local],
        dtype=torch.float32,
        device=env.device,
    ).unsqueeze(0)


def _object_rotation_in_robot_root_frame(
    env: ManagerBasedEnv, robot_cfg: SceneEntityCfg, object_cfg: SceneEntityCfg
) -> agx.Quat:
    robot = env.scene.articulations[robot_cfg.name]
    body = env.scene.rigid_bodies[object_cfg.name].body
    # AGX composes quaternions in row-vector order: apply world-to-root last.
    return body.getRotation() * robot.ref_body.getRotation().inverse()


def _object_pose_in_end_effector_frame(
    env: ManagerBasedEnv, robot_cfg: SceneEntityCfg, object_cfg: SceneEntityCfg
) -> agx.AffineMatrix4x4:
    robot = env.scene.articulations[robot_cfg.name]
    frame_name = robot.cfg.ee_frame_name
    if frame_name is None:
        raise ValueError(f"Robot {robot_cfg.name!r} must configure ee_frame_name for relative object observations.")
    tool = robot.get_observer_frame(frame_name)
    body = env.scene.rigid_bodies[object_cfg.name].body
    return body.getTransform() * tool.getTransform().inverse()
