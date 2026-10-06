from __future__ import annotations

import math
from typing import TYPE_CHECKING

import agx
import numpy as np
import torch

from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.managers.command_manager import CommandTerm

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv

    from . import velocity_command_cfg


class UniformVelocityCommand(CommandTerm):
    cfg: velocity_command_cfg.UniformVelocityCommandCfg

    def __init__(self, cfg: velocity_command_cfg.UniformVelocityCommandCfg, env: ManagerBasedEnv) -> None:
        self.robot: Articulation = env.scene.assets["robot"]
        self._elapsed_time = 0.0
        self._current_resample_time = 0.0

        super().__init__(cfg, env)

    def _resample(self) -> None:
        """Generates a new command and resets the timer."""
        ranges = self.cfg.ranges

        # If curriculum is disabled, hold a zero command instead of sampling.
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

            # Deadzone for near-zero planar velocity commands.
            if np.linalg.norm([vx, vy]) <= 0.2:
                vx = 0.0
                vy = 0.0

        command = torch.tensor([vx, vy, wz, heading], device=self.device, dtype=torch.float32)
        self._apply_command(command)

        self._current_resample_time = float(np.random.uniform(*self.cfg.resampling_time_range))
        self._elapsed_time = 0.0

    def compute(self, dt: float) -> None:
        """Runs once per policy step after the inner decimation loop."""

        if self.is_overridden:
            return

        # Resample at the start of the policy step after the previous command
        # has been active for the configured duration.
        if self.cfg.curriculum and self._elapsed_time >= self._current_resample_time:
            self._resample()

        if self.cfg.heading_command:
            command = self.command
            pelvis = self.robot.ref_body

            forward_local = agx.Vec3(1.0, 0.0, 0.0)
            forward_world = pelvis.getFrame().transformVectorToWorld(forward_local)

            forward_x, forward_y, _ = forward_world
            current_heading = math.atan2(forward_y, forward_x)
            target_heading = command[3].item()

            error = target_heading - current_heading

            # Wrap to pi
            error = (error + math.pi) % (2 * math.pi) - math.pi

            # Update the turning velocity (wz)
            command[2] = max(-1.0, min(1.0, 0.5 * error))

        self._elapsed_time += float(dt)

    def _update_metrics(self) -> None:
        pass
