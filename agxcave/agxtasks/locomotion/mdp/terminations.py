import numpy as np
import torch
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg


def base_height(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_scanner_cfg: SceneEntityCfg | None = None,
    limit: float = 0.6,
) -> torch.Tensor:
    """Terminate when the robot's base falls below the height threshold."""

    robot: Articulation = env.scene.assets[robot_cfg.name]
    pelvis_position = robot.ref_body.getPosition()
    pelvis_z = pelvis_position.z()
    ground_z = 0.0

    if height_scanner_cfg is not None:
        height_scanner = env.scene.sensors[height_scanner_cfg.name]
        pelvis_xy = np.array([pelvis_position.x(), pelvis_position.y()], dtype=np.float64)
        ground_z = height_scanner.get_height_from_point(pelvis_xy)

    relative_height = pelvis_z - ground_z
    has_fallen = relative_height < limit

    if has_fallen:
        env.extras["termination_reason"] = "fallen"

    return torch.tensor([has_fallen], device=env.device, dtype=torch.bool)


def time_out(env: ManagerBasedEnv, limit: int) -> torch.Tensor:
    """Terminate if the episode reaches the maximum step limit."""

    timed_out = env.step_count >= limit

    if timed_out:
        env.extras["termination_reason"] = "time_out"

    return torch.tensor([timed_out], device=env.device, dtype=torch.bool)
