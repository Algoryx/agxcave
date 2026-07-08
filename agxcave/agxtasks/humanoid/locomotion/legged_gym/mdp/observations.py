from typing import Mapping, Sequence

import torch
import numpy as np
import agx

from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.mdp import observations as core_mdp_obs
from agxcave.agxtasks.humanoid.locomotion.legged_gym.mdp import contact_utils


def base_lin_vel(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot")) -> torch.Tensor:
    """Returns pelvis linear velocity in the pelvis-local frame with observation scaling."""
    robot: Articulation = env.scene.assets[robot_cfg.name]
    # Articulation caches the pelvis body as ref_body when the asset is built.
    pelvis = robot.ref_body

    local_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getVelocity())
    return 2.0 * torch.tensor(
        [local_vel.x(), local_vel.y(), local_vel.z()], device=env.device, dtype=torch.float32
    ).unsqueeze(0)


def base_ang_vel(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot")) -> torch.Tensor:
    """Returns pelvis angular velocity in the pelvis-local frame with observation scaling."""
    robot: Articulation = env.scene.assets[robot_cfg.name]
    pelvis = robot.ref_body

    local_ang_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getAngularVelocity())
    return 0.25 * torch.tensor(
        [local_ang_vel.x(), local_ang_vel.y(), local_ang_vel.z()], device=env.device, dtype=torch.float32
    ).unsqueeze(0)


def projected_gravity(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot")) -> torch.Tensor:
    """Returns the world gravity vector expressed in the pelvis-local frame."""
    robot: Articulation = env.scene.assets[robot_cfg.name]
    pelvis = robot.ref_body

    gravity_world = agx.Vec3(0.0, 0.0, -1.0)
    proj_grav = pelvis.getFrame().transformVectorToLocal(gravity_world)
    return torch.tensor(
        [proj_grav.x(), proj_grav.y(), proj_grav.z()], device=env.device, dtype=torch.float32
    ).unsqueeze(0)


def joint_pos_rel(
    env: ManagerBasedEnv,
    joint_names: Sequence[str],
    ref_p: Mapping[str, float],
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
) -> torch.Tensor:
    """Returns relative joint positions not absolute ones."""
    robot: Articulation = env.scene.assets[robot_cfg.name]

    positions = robot.joint_interface.positions(joint_names)
    vals = [positions[jname] - ref_p[jname] for jname in joint_names]
    return torch.tensor(vals, device=env.device, dtype=torch.float32).unsqueeze(0)


# helper for gait_phase and stance_mask.
def get_gait_phase(env: ManagerBasedEnv) -> float:
    """Returns the normalized gait phase in [0, 1)."""
    cycle_time = getattr(env, "cycle_time", 0.64)
    phase_offset = getattr(env, "gait_phase_offset", 0.0)

    step = getattr(env, "step_count", 0)

    phase = phase_offset + (float(step) * env.step_dt) / cycle_time
    return float(phase - np.floor(phase))


def gait_phase(env: ManagerBasedEnv) -> torch.Tensor:
    """Returns the sin/cos phase of the gait cycle."""
    phase = get_gait_phase(env)
    sin_p = np.sin(2 * np.pi * phase)
    cos_p = np.cos(2 * np.pi * phase)
    return torch.tensor([sin_p, cos_p], device=env.device, dtype=torch.float32).unsqueeze(0)


def stance_mask(env: ManagerBasedEnv) -> torch.Tensor:
    """Returns [left_stance, right_stance] with a small double-support overlap."""
    phase = get_gait_phase(env)
    sin_pos = np.sin(2 * np.pi * phase)

    left_stance = 1.0 if sin_pos >= -0.1 else 0.0
    right_stance = 1.0 if sin_pos < 0.1 else 0.0

    return torch.tensor([left_stance, right_stance], device=env.device, dtype=torch.float32).unsqueeze(0)


def foot_contact(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot")) -> torch.Tensor:
    """Returns exact contact based on >1 Newton force using cached signed foot forces."""
    foot_forces = contact_utils.foot_contact_forces(env, robot_cfg)

    left_contact = 1.0 if foot_forces[0, 2] > 1.0 else 0.0
    right_contact = 1.0 if foot_forces[1, 2] > 1.0 else 0.0

    return torch.tensor([left_contact, right_contact], device=env.device, dtype=torch.float32).unsqueeze(0)


def scaled_joint_velocities(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    joint_names: Sequence[str],
) -> torch.Tensor:
    """Returns joint velocities from the core framework with observation scaling."""

    raw_vel = core_mdp_obs.robot_joint_velocities(env, asset_cfg=asset_cfg, joint_names=joint_names)
    return raw_vel * 0.05


def scaled_commands(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Returns scaled command observations: [vx, vy, wz]."""
    command = env.command_manager.get_command(command_name)

    scale = torch.tensor([2.0, 2.0, 0.25], device=env.device, dtype=torch.float32)
    return (command[:3].to(env.device) * scale).unsqueeze(0)
