from typing import Sequence
from agxPythonModules.utils.callbacks import GamepadCallback as Gamepad

from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator


class GamepadControl:
    '''
    Implements gamepad control for the excavator folloing iso standard as close as possible:
    https://en.wikipedia.org/wiki/Excavator_controls
    
    ISO excavator controls:
    left stick x = slew, left stick y = arm(stick),
    right stick x = bucket, right stick y = boom.
    '''

    def __init__(
        self,
        robot: KomatsuExcavator,
        joints: Sequence[str] | None = None,
        deadzone: float = 0.1,
        vel_scale: float = 0.5,
    ):
        self.robot = robot
        if joints is None:
            self._joints = (
                "boom_left_hinge_joint",
                "arm_hinge_joint",
                "bucket_curl_hinge_joint",
                "slew_hinge_joint",
            )
        else:
            self._joints = joints

        self.deadzone = deadzone
        self.vel_scale = vel_scale

        # Precompute joint groups once.
        self._boom_joints = tuple(j for j in self._joints if "boom" in j)
        self._arm_joints = tuple(j for j in self._joints if "arm" in j)
        self._bucket_joints = tuple(j for j in self._joints if "bucket" in j)
        self._slew_joints = tuple(j for j in self._joints if "slew" in j)

        self._last_cmd: dict[str, float] = {j: 0.0 for j in self._joints}

        self._bind_gamepad()

        for jname in self._joints:
            self.axis_callback(0.0, jname)

    def _bind_gamepad(self) -> None:
        # ISO excavator controls:
        # left stick x = slew, left stick y = arm(stick),
        # right stick x = bucket, right stick y = boom.

        def boom_axis(data) -> None:
            v = float(data.value)
            for jname in self._boom_joints:
                self.axis_callback(v, jname)

        def arm_axis(data) -> None:
            v = -float(data.value)
            for jname in self._arm_joints:
                self.axis_callback(v, jname)

        def bucket_axis(data) -> None:
            v = float(data.value)
            for jname in self._bucket_joints:
                self.axis_callback(v, jname)

        def slew_axis(data) -> None:
            v = float(data.value)
            for jname in self._slew_joints:
                self.axis_callback(v, jname)

        Gamepad.bind(
            name="boom_axis",
            axis=Gamepad.Axis.RightVertical,
            callback=boom_axis,
        )
        Gamepad.bind(
            name="arm_axis",
            axis=Gamepad.Axis.LeftVertical,
            callback=arm_axis,
        )
        Gamepad.bind(
            name="bucket_axis",
            axis=Gamepad.Axis.RightHorizontal,
            callback=bucket_axis,
        )
        Gamepad.bind(
            name="slew_axis",
            axis=Gamepad.Axis.LeftHorizontal,
            callback=slew_axis,
        )

    def axis_callback(self, value: float, joint_name: str) -> None:
        if abs(value) < self.deadzone:
            value = 0.0
        target = float(value) * self.vel_scale
        self.robot.set_joint_velocity_target({joint_name: target})
        self._last_cmd[joint_name] = target

    @property
    def last_cmd(self) -> dict[str, float]:
        return self._last_cmd
