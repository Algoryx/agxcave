from __future__ import annotations

import random
from typing import TYPE_CHECKING

import torch

import agx
from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.managers.command_manager import CommandTerm

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv
    from . import commands_cfg


class UniformPositionCommand(CommandTerm):
    """Samples a random [x, y, z] target position each episode (or at fixed intervals).

    Writes ``env.reach_target_pos`` so that existing reward/termination functions
    (``ref_position_tracking_reward``, ``ref_position_reached``, etc.) work without change.

    When ``cfg.reached_threshold > 0``, a new target is immediately resampled each time
    the end-effector comes within that distance of the current target (Isaac Lab style).
    """

    cfg: commands_cfg.UniformPositionCommandCfg

    def __init__(self, cfg: commands_cfg.UniformPositionCommandCfg, env: ManagerBasedEnv):
        sim = simulation()
        frame: agx.ObserverFrame | None = sim.getObserverFrame(cfg.frame_name)  # type: ignore
        if frame is None:
            raise RuntimeError(
                f"ObserverFrame {cfg.frame_name!r} configured in UniformPositionCommandCfg was not found in simulation!"
            )
        self.frame: agx.ObserverFrame = frame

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

        self._apply_command(torch.tensor([x, y, z], dtype=torch.float32))

        # Sample next resampling interval
        lo, hi = self.cfg.resampling_time_range
        self._time_left = random.uniform(lo, hi)

    def _on_command_changed(self) -> None:
        assert self._command is not None
        self._env.reach_target_pos = self._command.detach().cpu().tolist()
        self._move_marker()

    def _update_metrics(self) -> None:
        assert self._command is not None
        ref_pos = self.frame.getPosition()
        pos_t = torch.tensor([ref_pos.x(), ref_pos.y(), ref_pos.z()], dtype=torch.float32, device=self.device)
        dist = torch.norm(self._command.to(self.device) - pos_t)
        self.metrics["ee_dist_to_target"] = dist

    def reset(self) -> dict:
        extras = super().reset()
        extras["num_reached"] = self._num_reached
        self._num_reached = 0
        return extras

    def compute(self, dt: float) -> None:
        if not self.is_overridden:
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
            if self._marker_frame is None or self._command is None:
                return
            pos = self._command.tolist()
            transform = agx.AffineMatrix4x4()
            transform.setTranslate(agx.Vec3(*pos))
            self._marker_frame.setTransform(transform)
        except Exception:
            pass
