from __future__ import annotations

import torch
import math
import numpy as np
import agx
from agxcave.agxenvs.managers.command_manager import CommandTerm
from agxcave.agxenvs.assets.unitree.unitree import UnitreeH1

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from . import velocity_command_cfg

class UniformVelocityCommand(CommandTerm):
    cfg: velocity_command_cfg.UniformVelocityCommandCfg

    def __init__(self, cfg, env):
        self.robot: UnitreeH1 = env.scene.assets["robot"]
        self._elapsed_time = 0.0
        self._current_resample_time = 0.0
        
        super().__init__(cfg, env)

    def _resample(self):
        """Generates a new command for our single robot."""
        ranges = self.cfg.ranges

        # If curriculum is turned off, we can just set everything to 0. Otherwise, we sample new commands.
        if not self.cfg.curriculum:
            vx = 0.0
            vy = 0.0
            heading = 0.0
            wz = 0.0
        else:
            vx = np.random.uniform(*ranges.lin_vel_x)
            vy = np.random.uniform(*ranges.lin_vel_y)

            if self.cfg.heading_command:
                heading = np.random.uniform(*ranges.heading)
                wz = 0.0
            else:
                heading = 0.0
                wz = np.random.uniform(*ranges.ang_vel_z)

            # Omar's deadzone
            if np.linalg.norm([vx, vy]) <= 0.2:
                vx = 0.0
                vy = 0.0

        if self._command is None:
            self._command = torch.zeros(4, device=self.device, dtype=torch.float32)

        self._command[0] = vx
        self._command[1] = vy
        self._command[2] = wz
        self._command[3] = heading

        self._current_resample_time = float(np.random.uniform(*self.cfg.resampling_time_range))
        self._elapsed_time = 0.0



    def compute(self, dt: float):
        """Runs once per policy step, before the inner decimation loop."""

        # Resample at the start of the policy step after the previous command
        # has been active for the configured duration.
        if self.cfg.curriculum and self._elapsed_time >= self._current_resample_time:
            self._resample()

        # ACTIVE HEADING MATH
        if self.cfg.heading_command:
            pelvis = self.robot.ref_body

            forward_local = agx.Vec3(1.0, 0.0, 0.0)
            forward_world = pelvis.getFrame().transformVectorToWorld(forward_local)

            current_heading = math.atan2(forward_world.y(), forward_world.x())
            target_heading = self._command[3].item()

            error = target_heading - current_heading

            # Wrap to pi
            error = (error + math.pi) % (2 * math.pi) - math.pi

            # Update the turning velocity (wz)
            self._command[2] = max(-1.0, min(1.0, 0.5 * error))

        self._elapsed_time += float(dt)


    def _update_metrics(self):
        pass