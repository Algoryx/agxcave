# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import agx, agxRender, agxCollide, agxOSG

from agxcave.agxenvs.managers import CommandTerm

if TYPE_CHECKING:
    from .pose_command_cfg import UniformPositionCommandCfg
    from agxcave.agxenvs import ManagerBasedEnv


def create_sphere_marker(env, position: agx.Vec3, radius: float =0.05, color=None):
    # 1) build body + geometry
    body = agx.RigidBody(agxCollide.Geometry(agxCollide.Sphere(radius)))
    body.setMotionControl(agx.RigidBody.KINEMATICS)
    body.setEnable(True)
    body.setPosition(position)
    body.setName("Target")

    # 2) add to simulation **before** creating the visual
    env.sim.add(body)

    # 3) create visual node
    node = agxOSG.createVisual(body, env.root)  # now it will update
    agxOSG.setDiffuseColor(
        node,
        (color or agxRender.Color.Red())
    )
    return body

class UniformPositionCommand(CommandTerm):
    """Uniform sampler for a 1-DoF prismatic joint."""

    cfg: UniformPositionCommandCfg

    def __init__(self, cfg: UniformPositionCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        robot = env.scene.assets[cfg.asset_name]
        self.tool = robot.bodies[cfg.tool_name]

        self.metrics["abs_error"] = torch.zeros(1, device=self.device)

    def _resample(self):
        """Sample xyz target within the user-defined ranges."""
        rng = self.cfg.ranges
        low  = torch.tensor([rng.x[0], rng.y[0], rng.z[0]], device=self.device)
        high = torch.tensor([rng.x[1], rng.y[1], rng.z[1]], device=self.device)
        goal = low + torch.rand(3, device=self.device) * (high - low)  # 3-D vector
        self._set_command(goal)

    def _update_metrics(self):
        p = self.tool.getPosition()                     # agx.Vec3
        cur = torch.tensor([p.x(), p.y(), p.z()],   # → (3,)
                            device=self.device)
        self.metrics["abs_error"] =  torch.norm(cur - self.command)  

    def set_debug_vis(self, debug_vis: bool):
        if not debug_vis:
            self._marker.setEnable(False)
            return
        if debug_vis:
            pos = agx.Vec3(*self.command[:3].cpu().tolist())
            if not hasattr(self, "_marker"):
                self._marker = create_sphere_marker(self._env, pos)
                self._env.sim.add(self._marker)
