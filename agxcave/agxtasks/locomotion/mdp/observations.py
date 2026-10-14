from typing import Sequence, cast

import torch
import numpy as np

from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.sensors import ContactSensor
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp import observations as core_mdp_obs
from agxcave.agxenvs.assets.unitree_h1.unitree_h1 import UNITREE_H1_FOOT_BODY_NAMES

from .curriculums import WalkingCurriculum


# helper for gait_phase and stance_mask.
def get_gait_phase(env: ManagerBasedEnv) -> float:
    """Returns the normalized gait phase in [0, 1)."""
    assert env.curriculum_manager is not None
    curriculum = env.curriculum_manager.get_term("vel_prog")
    assert isinstance(curriculum, WalkingCurriculum)

    step = getattr(env, "step_count", 0)

    phase = curriculum.gait_phase_offset + (float(step) * env.step_dt) / curriculum.cycle_time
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


def foot_contact(env: ManagerBasedEnv, contact_sensor_name: str = "contact_sensor") -> torch.Tensor:
    """Return H1 foot contact based on cached net contact forces."""
    sensor = cast(ContactSensor, env.scene.sensors[contact_sensor_name])
    foot_forces = sensor.net_forces(UNITREE_H1_FOOT_BODY_NAMES)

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
