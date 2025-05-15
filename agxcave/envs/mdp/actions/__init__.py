from dataclasses import dataclass
from typing import Callable, Dict, Union, Tuple

import agxSDK
from agxPythonModules.utils.environment import application, simulation, root, init_app
from agxPythonModules.utils.callbacks import KeyboardCallback as KeyboardInput


@dataclass
class Actuator:
    setter: Callable[[float], None]
    scale: float


class VelocityControllerBase:
    def __init__(self, excavator, *,
                 driving_speed: float = 1.0,
                 rot_speed: float = 0.2,
                 boom_speed: float = 0.1,
                 arm_speed: float = 0.1,
                 bucket_speed: float = 0.2,
                 tilt_speed: float = 0.1,
                 bucket_rot_speed: float = 0.3):
        self.exc = excavator
        self.actuators = {
            "drive": [
                Actuator(self.exc.set_left_track_driving_speed,  driving_speed),
                Actuator(self.exc.set_right_track_driving_speed, driving_speed),
            ],
            "spin": [
                Actuator(self.exc.set_body_rot_speed, rot_speed),
            ],
            "boom": [
                Actuator(lambda v: self.exc.set_cylinder_speed(v, "right_boom_cyl"), boom_speed),
                Actuator(lambda v: self.exc.set_cylinder_speed(v, "left_boom_cyl"),  boom_speed),
            ],
            "arm": [
                Actuator(lambda v: self.exc.set_cylinder_speed(v, "arm_cyl"), arm_speed),
            ],
            "bucket": [
                Actuator(lambda v: self.exc.set_cylinder_speed(v, "bucket_cyl"), bucket_speed),
            ],
            "tilt": [
                Actuator(lambda v: self.exc.set_cylinder_speed( v, "right_tilt_cyl"), tilt_speed),
                Actuator(lambda v: self.exc.set_cylinder_speed(-v, "left_tilt_cyl"),  tilt_speed),
            ],
            "bucket_rot": [
                Actuator(self.exc.set_bucket_rot_speed, bucket_rot_speed),
            ],
        }

    def apply(self, action: str, value: float) -> None:
        for act in self.actuators[action]:
            act.setter(value * act.scale)

