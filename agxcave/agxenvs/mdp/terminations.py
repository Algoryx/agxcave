from __future__ import annotations

import numpy as np
import torch

from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg


def time_out(env, limit: int):
    # env.step_count you track in your ManagerBasedEnv
    timed_out = env.step_count >= limit

    if timed_out:
        env.extras["termination_reason"] = "fail"

    return torch.tensor([timed_out], device=env.device)


def base_height(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot"),
    height_scanner_cfg: SceneEntityCfg | None = None,
    ground_height: float = 0.0,
    limit: float = 0.6,
) -> torch.Tensor:
    """Terminate when the reference body falls below ``limit`` above the terrain."""
    robot = env.scene.assets[robot_cfg.name]
    assert isinstance(robot, Articulation)

    base_x, base_y, base_z = robot.ref_body.getPosition()
    ground_z = ground_height
    if height_scanner_cfg is not None:
        height_scanner = env.scene.sensors[height_scanner_cfg.name]
        scanner_height = height_scanner.get_height_from_point(np.array([base_x, base_y], dtype=np.float64))
        if np.isfinite(scanner_height):
            ground_z = scanner_height

    has_fallen = base_z - ground_z < limit
    if has_fallen:
        env.extras["termination_reason"] = "fallen"
    return torch.tensor([has_fallen], device=env.device, dtype=torch.bool)
