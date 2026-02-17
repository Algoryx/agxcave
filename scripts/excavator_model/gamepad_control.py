from typing import Sequence
from agxPythonModules.utils.callbacks import GamepadCallback as Gamepad

from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator


class GamepadControl:
    """
    Implements gamepad control for the excavator folloing iso standard as close as possible:
    https://en.wikipedia.org/wiki/Excavator_controls

    ISO excavator controls:
    left stick x = slew, left stick y = arm(stick),
    right stick x = bucket, right stick y = boom.

    Additional convenient controls:
    left/right trigger = bucket tilt,
    left/right bumper = bucket rotation.


    TODO
    Stale values at initalization cause movement before we "touch" all controls.
    I cannot figure out a nice solutions right now.
    """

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
                "boom_right_hinge_joint",
                "arm_hinge_joint",
                "bucket_curl_hinge_joint",
                "bucket_rot_hinge_joint",
                "bucket_right_tilt_prismatic_joint",
                "slew_hinge_joint",
            )
        else:
            self._joints = joints

        self.deadzone = deadzone
        self.vel_scale = vel_scale

        # Command only primary joints; mimics are handled by controllers.
        self._boom_joint = self._find_joint("boom_right_hinge_joint", "boom_left_hinge_joint")
        self._arm_joint = self._find_joint("arm_hinge_joint")
        self._bucket_curl_joint = self._find_joint("bucket_curl_hinge_joint")
        self._bucket_rot_joint = self._find_joint("bucket_rot_hinge_joint")
        self._bucket_tilt_joint = self._find_joint(
            "bucket_right_tilt_prismatic_joint",
            "bucket_left_tilt_prismatic_joint",
        )
        self._slew_joint = self._find_joint("slew_hinge_joint")
        self._left_trigger_value = 0.0
        self._right_trigger_value = 0.0

        self._last_cmd: dict[str, float] = {j: 0.0 for j in self._joints}

        self._bind_gamepad()

        for jname in self._joints:
            self.axis_callback(0.0, jname)

    def _bind_gamepad(self) -> None:

        def boom_axis(data) -> None:
            if self._boom_joint is not None:
                self.axis_callback(data.value, self._boom_joint)

        def arm_axis(data) -> None:
            if self._arm_joint is not None:
                self.axis_callback(-data.value, self._arm_joint)

        def bucket_axis(data) -> None:
            if self._bucket_curl_joint is not None:
                self.axis_callback(data.value, self._bucket_curl_joint)

        def slew_axis(data) -> None:
            if self._slew_joint is not None:
                self.axis_callback(data.value, self._slew_joint)

        def bucket_tilt_left_trigger(data) -> None:
            if self._bucket_tilt_joint is None:
                return
            self._left_trigger_value = data.value
            self._update_bucket_tilt()

        def bucket_tilt_right_trigger(data) -> None:
            if self._bucket_tilt_joint is None:
                return
            self._right_trigger_value = data.value
            self._update_bucket_tilt()

        def left_bumper_button(data) -> None:
            if self._bucket_rot_joint is not None:
                self.axis_callback(-1.0 if data.down else 0.0, self._bucket_rot_joint)

        def right_bumper_button(data) -> None:
            if self._bucket_rot_joint is not None:
                self.axis_callback(1.0 if data.down else 0.0, self._bucket_rot_joint)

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
        Gamepad.bind(
            name="bucket_tilt_trigger_left",
            axis=Gamepad.Axis.LeftTrigger,
            callback=bucket_tilt_left_trigger,
        )
        Gamepad.bind(
            name="bucket_tilt_trigger_right",
            axis=Gamepad.Axis.RightTrigger,
            callback=bucket_tilt_right_trigger,
        )
        Gamepad.bind(
            name="bucket_rot_left_bumper",
            button=Gamepad.Button.LeftBumper,
            callback=left_bumper_button,
        )
        Gamepad.bind(
            name="bucket_rot_right_bumper",
            button=Gamepad.Button.RightBumper,
            callback=right_bumper_button,
        )

    def axis_callback(self, value: float, joint_name: str) -> None:
        if abs(value) < self.deadzone:
            value = 0.0
        target = value * self.vel_scale
        self.robot.set_joint_velocity_target({joint_name: target})
        self._last_cmd[joint_name] = target

    @property
    def last_cmd(self) -> dict[str, float]:
        return self._last_cmd

    def _find_joint(self, *candidates: str) -> str | None:
        for candidate in candidates:
            if candidate in self._joints:
                return candidate
        return None

    def _update_bucket_tilt(self) -> None:
        if self._bucket_tilt_joint is None:
            return
        self.axis_callback(
            self._left_trigger_value - self._right_trigger_value,
            self._bucket_tilt_joint,
        )
