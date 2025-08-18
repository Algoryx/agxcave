import numpy as np

from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895


def drive_velocity_input(forwarder: Forwarder895, velocity: float):
    """
    Set the target velocity of the vehicle in m/s
    """
    forwarder.engine_control.set_target_speed(velocity)
    angular_speed = velocity / forwarder.bogies[0].wheel_radius  # type: ignore

    final_ratio = float(np.prod([6.0, 3.0]))
    forwarder.signals.send("engine_vel_input", abs(final_ratio*angular_speed))
    if velocity < 0:
        forwarder.signals.send("gear_input", -1)
    elif velocity > 0:
        forwarder.signals.send("gear_input", 1)


def articulation_velocity_input(forwarder: Forwarder895, angular_velocity: float):
    forwarder.signals.send("articulation_vel_input", -angular_velocity)


def slew_velocity_input(forwarder: Forwarder895, angular_velocity: float):
    forwarder.signals.send("slew_vel_input", angular_velocity)


def boom_velocity_input(forwarder: Forwarder895, velocity: float):
    forwarder.signals.send("boom_cylinder_vel_input", velocity)


def stick_velocity_input(forwarder: Forwarder895, velocity: float):
    forwarder.signals.send("stick_cylinder_vel_input", -velocity)


def extension_velocity_input(forwarder: Forwarder895, velocity: float):
    forwarder.signals.send("extension_vel_input", -velocity)


def grapple_grip_velocity_input(forwarder: Forwarder895, velocity: float):
    forwarder.signals.send("grapple_vel_input", velocity)


def grapple_rotate_velocity_input(forwarder: Forwarder895, angular_velocity: float):
    forwarder.signals.send("grapple_rot_vel_input", angular_velocity)
