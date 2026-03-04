import math
import random

import torch

from dataclasses import MISSING

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers.manager_term_cfg import CommandTermCfg
from agxcave.agxenvs.managers.command_manager import CommandTerm


class UniformPositionCommand(CommandTerm):
    """Samples a random [x, y, z] target position each episode (or at fixed intervals).

    Writes ``env.reach_target_pos`` so that existing reward/termination functions
    (``ee_position_tracking_reward``, ``ee_position_reached``, etc.) work without change.

    When ``cfg.reached_threshold > 0``, a new target is immediately resampled each time
    the end-effector comes within that distance of the current target (Isaac Lab style).
    """

    def __init__(self, cfg: "UniformPositionCommandCfg", env):
        self._time_left: float = 0.0
        self._marker_frame = None
        self._num_reached: int = 0
        self._cos_yaw: float | None = None
        self._sin_yaw: float | None = None
        super().__init__(cfg, env)

    # ------------------------------------------------------------------
    # CommandTerm interface
    # ------------------------------------------------------------------

    def _resample(self) -> None:
        pr = self.cfg.position_range
        x = random.uniform(*pr.get("x", (0.0, 0.0)))
        y = random.uniform(*pr.get("y", (4.0, 6.0)))
        z = random.uniform(*pr.get("z", (1.0, 3.0)))

        self._set_command(torch.tensor([x, y, z], dtype=torch.float32))

        # Write to env attribute for backward-compatibility
        self._env.reach_target_pos = [x, y, z]

        # Sample next resampling interval
        lo, hi = self.cfg.resampling_time_range
        self._time_left = random.uniform(lo, hi)

        self._move_marker()

    def _update_metrics(self) -> None:
        robot = self._env.scene.assets.get("robot")
        if robot is None:
            return
        ee_pos = robot.tool.tool_tip.getPosition()
        ee_t = torch.tensor(
            [ee_pos.x(), ee_pos.y(), ee_pos.z()], dtype=torch.float32, device=self.device
        )
        dist = torch.norm(self._command.to(self.device) - ee_t)
        self.metrics["ee_dist_to_target"] = dist

    def reset(self) -> dict:
        extras = super().reset()
        extras["num_reached"] = self._num_reached
        self._num_reached = 0
        return extras

    def compute(self, dt: float) -> None:
        self._time_left -= dt
        if self._time_left <= 0.0:
            self._resample()
        super().compute(dt)
        # Count reaches for metrics — no resampling on reach (timer-only, like Isaac Lab)
        if self.cfg.reached_threshold > 0.0 and "ee_dist_to_target" in self.metrics:
            if float(self.metrics["ee_dist_to_target"]) < self.cfg.reached_threshold:
                self._num_reached += 1

    # ------------------------------------------------------------------
    # Debug visualisation
    # ------------------------------------------------------------------

    def set_debug_vis(self, debug_vis: bool) -> None:
        try:
            import agx
            import agxOSG

            if self._marker_frame is None:
                self._marker_frame = agx.ObserverFrame("reach_target_frame")
                self._env.scene.sim.add(self._marker_frame)
                root = getattr(self._env.scene, "root", None)
                if root is not None:
                    agxOSG.createVisual(self._marker_frame, root, 0.8)

            if self._command is not None:
                self._move_marker()
        except Exception:
            pass

    def _move_marker(self) -> None:
        try:
            import agx

            if self._marker_frame is None or self._command is None:
                return
            pos = self._command.tolist()
            transform = agx.AffineMatrix4x4()
            transform.setTranslate(agx.Vec3(*pos))
            self._marker_frame.setTransform(transform)
        except Exception:
            pass


@configclass
class UniformPositionCommandCfg(CommandTermCfg):
    class_type: type = UniformPositionCommand
    position_range: dict = MISSING
    reached_threshold: float = 0.0
    """Resample a new target when the EE comes within this distance (metres). 0 = disabled."""
