from __future__ import annotations
import agx
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator


# -------------- Velocity control inputs -----------------

def boom_velocity_input(excavator: KomatsuExcavator, velocity: float) -> None:
    excavator.signals.send("boom_l_cyl_vel_input", velocity)
    excavator.signals.send("boom_r_cyl_vel_input", velocity)

def arm_velocity_input(excavator: KomatsuExcavator, velocity: float) -> None:
    excavator.signals.send("arm_cyl_vel_input", velocity)

def bucket_tilt_velocity_input(excavator: KomatsuExcavator, velocity: float) -> None:
    excavator.signals.send("tilt_l_cyl_vel_input", velocity)
    excavator.signals.send("tilt_r_cyl_vel_input", -velocity)

def bucket_curl_velocity_input(excavator: KomatsuExcavator, velocity: float) -> None:
    excavator.signals.send("bucket_cyl_vel_input", velocity)

def bucket_rot_velocty_input(excavator: KomatsuExcavator, velocity: float) -> None:
    excavator.signals.send("bucket_rot_vel_input", velocity)

# -------------- Force control inputs -----------------

def boom_force_input(excavator: KomatsuExcavator, force: float) -> None:
    excavator.signals.send("boom_l_cyl_force_input", agx.Vec2(force, force))
    excavator.signals.send("boom_r_cyl_force_input", agx.Vec2(force, force))

def arm_force_input(excavator: KomatsuExcavator, force: float) -> None:
    excavator.signals.send("arm_cyl_force_input", agx.Vec2(force, force))

def bucket_curl_force_input(excavator: KomatsuExcavator, force: float) -> None:
    excavator.signals.send("bucket_cyl_force_input", agx.Vec2(force, force))

def bucket_rot_torque_input(excavator: KomatsuExcavator, torque: float) -> None:
    excavator.signals.send("bucket_rot_torque_input", agx.Vec2(torque, torque))

def bucket_tilt_force_input(excavator: KomatsuExcavator, force: float) -> None:
    excavator.signals.send("tilt_l_cyl_force_input", agx.Vec2(force, force))
    excavator.signals.send("tilt_r_cyl_force_input", agx.Vec2(-force, -force))
