import numpy as np

from agxcave.agxenvs.assets.models.KomatsuForwarder.forwarder_895 import Forwarder895

def target_velocity_input(forwarder: Forwarder895, velocity: float):
    """
    Set the target velocity of the vehicle in m/s
    """
    forwarder.engine_control.set_target_speed(velocity)
    angular_speed = velocity / forwarder.bogies[0].wheel_radius

    final_ratio = float(np.prod([6.0, 3.0]))
    forwarder.signals.send("engine_vel_input", abs(final_ratio*angular_speed))
    if velocity < 0:
        forwarder.signals.send("gear_input", -1)
    elif velocity > 0:
        forwarder.signals.send("gear_input", 1)
