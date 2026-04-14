from __future__ import annotations

import torch
import math
import numpy as np
import agx
from agxcave.agxenvs.managers.command_manager import CommandTerm
from agxcave.agxenvs.assets.Humanoid.humanoid import Humanoid

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from . import velocity_command_cfg

class UniformVelocityCommand(CommandTerm):
    cfg: velocity_command_cfg.UniformVelocityCommandCfg

    def __init__(self, cfg, env):
        self.robot: Humanoid = env.scene.assets["robot"]
        self._step_counter = 0  # Just a simple integer for our timer!
        
        super().__init__(cfg, env)

    def _resample(self):
        """Generates a new random command for our single robot."""
        ranges = self.cfg.ranges
        
        vx = np.random.uniform(*ranges.lin_vel_x)
        vy = np.random.uniform(*ranges.lin_vel_y)
        
        if self.cfg.heading_command:
            heading = np.random.uniform(*ranges.heading)
            wz = 0.0 # Computed dynamically
        else:
            heading = 0.0
            wz = np.random.uniform(*ranges.ang_vel_z)
            
        # Omar's Deadzone
        if np.linalg.norm([vx, vy]) <= 0.2:
            vx = 0.0
            vy = 0.0
            
        # Create the 1D tensor if it doesn't exist yet
        if self._command is None:
            self._command = torch.zeros(4, device=self.device, dtype=torch.float32)

        self._command[0] = vx
        self._command[1] = vy
        self._command[2] = wz
        self._command[3] = heading

        # Reset the timer
        self._step_counter = 0

    def compute(self, dt: float):
        """Runs EVERY physics step (50Hz). Checks timer and applies active heading."""
        
        # 1. THE 10-SECOND TIMER
        self._step_counter += 1
        if self._step_counter >= 500:  # 500 steps * 0.02s dt = 10.0 seconds
            self._resample()

        # 2. ACTIVE HEADING MATH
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

    def _update_metrics(self):
        pass