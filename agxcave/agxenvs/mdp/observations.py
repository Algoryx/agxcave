# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

import torch
import numpy as np
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg


def camera_rgb(env, camera_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return (1 , 3 , H , W)  float32  in [0,1]  – only if depth_camera == False."""
    cam = env.scene.assets[camera_cfg.name]
    img = cam.data                           # (H,W,3) uint8
    if img.ndim != 3:                        # camera running in depth mode
        raise RuntimeError("requested RGB but sensor is depth-only")
    t = (torch.from_numpy(img)
             .permute(2,0,1)                 # (3,H,W)
             .unsqueeze(0)
             .to(dtype=torch.float32) / 255.0)
    return t

def camera_depth(env, camera_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return (1 , 1 , H , W)  float32  depth (meters)."""
    cam = env.scene.assets[camera_cfg.name]
    depth = cam.data    
    if depth.shape[-1] != 1:                      # camera running in RGB mode
        raise RuntimeError("requested depth but sensor is RGB-only")
    t = (torch.from_numpy(depth)
             .permute(2,0,1)                 # (1,H,W)
             .unsqueeze(0)                   # (1,1,H,W)
             .to(dtype=torch.float32))
    return t

def joint_angles(env, robot_cfg: SceneEntityCfg, signal_names: list[str]) -> torch.Tensor:
    robot  = env.scene.assets[robot_cfg.name]
    angles = robot.signals.get_outputs(*signal_names)
    return torch.tensor(angles, device=env.device).unsqueeze(0) 

def generated_commands(env, command_name: str) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)        # (3,) or (1,3)
    if cmd.dim() == 1:                                          # make sure batch axis exists
        cmd = cmd.unsqueeze(0)                                  # (1,3)
    return cmd.to(env.device)