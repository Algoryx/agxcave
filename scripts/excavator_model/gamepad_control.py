from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Callable
from abc import ABC, abstractmethod

from agxPythonModules.utils.callbacks import GamepadCallback as Gamepad

from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator


@dataclass(slots=True)
class GamepadBinding:
    name: str
    callback: Callable[[Any], None]
    axis: Gamepad.Axis | None = None
    button: Gamepad.Button | None = None


class ExcavatorGamepadBase(ABC):

    _register: list[GamepadBinding]
    _last_cmd: dict[str, float]

    def __init__(
        self,
        robot: KomatsuExcavator,
        deadzone: float = 0.1,
        vel_scale: float = 0.5,
    ):
        self.robot = robot
        self.is_active = False
        self.deadzone = deadzone
        self.vel_scale = vel_scale

    @abstractmethod
    def reset(self) -> None: ...

    def activate(self) -> None:
        if self.is_active:
            return
        self.is_active = True
        for binding in self._register:
            Gamepad.bind(**asdict(binding))

    def deactivate(self) -> None:
        if not self.is_active:
            return
        self.is_active = False
        for binding in self._register:
            Gamepad.unbind(binding.name)

    def _apply_deadzone(self, value: float) -> float:
        return 0.0 if abs(value) < self.deadzone else value

    @property
    def last_cmd(self) -> dict[str, float]:
        return self._last_cmd

    @abstractmethod
    def _create_register(self) -> list[GamepadBinding]: ...


class ExcavatorArmGamepadController(ExcavatorGamepadBase):
    """Gamepad control for excavator arm + slew using ISO-like mapping."""

    _JOINTS = (
        "boom_right_hinge_joint",
        "arm_hinge_joint",
        "bucket_curl_hinge_joint",
        "bucket_rot_hinge_joint",
        "bucket_right_tilt_prismatic_joint",
        "slew_hinge_joint",
    )

    _AXIS_JOINT_MAP = (
        ("boom_axis", Gamepad.Axis.RightVertical, "boom_right_hinge_joint", 1.0),
        ("arm_axis", Gamepad.Axis.LeftVertical, "arm_hinge_joint", -1.0),
        ("bucket_axis", Gamepad.Axis.RightHorizontal, "bucket_curl_hinge_joint", 1.0),
        ("slew_axis", Gamepad.Axis.LeftHorizontal, "slew_hinge_joint", 1.0),
    )

    def __init__(
        self,
        robot: KomatsuExcavator,
        deadzone: float = 0.1,
        vel_scale: float = 0.5,
    ):
        super().__init__(
            robot,
            deadzone,
            vel_scale,
        )
        self.name = "arm"
        self._state: dict[str, float | bool] = {
            "lt": 0.0,
            "rt": 0.0,
            "lb": False,
            "rb": False,
        }
        self._last_cmd = {joint: 0.0 for joint in self._JOINTS}

        self._register = self._create_register()
        self.reset()

    def _create_register(self) -> list[GamepadBinding]:
        def axis_callback(data, joint, sign) -> None:
            value = self._apply_deadzone(data.value)
            target = value * sign * self.vel_scale
            self._last_cmd[joint] = target
            self.robot.set_joint_velocity_target({
                joint: target
            })

        def trigger_callback(data, key) -> None:
            value = self._apply_deadzone(data.value)
            self._state[key] = value
            self._update_bucket_tilt()

        def bumper_callback(data, key) -> None:
            self._state[key] = data.down
            self._update_bucket_rot()

        return [
            *[
                GamepadBinding(
                    name=f"{self.name}_{suffix}",
                    callback=lambda data, joint=joint, sign=sign: axis_callback(data, joint, sign),
                    axis=axis,
                )
                for suffix, axis, joint, sign in self._AXIS_JOINT_MAP
            ],
            GamepadBinding(
                name=f"{self.name}_bucket_tilt_trigger_left",
                callback=lambda data, key="lt": trigger_callback(data, key),
                axis=Gamepad.Axis.LeftTrigger,
            ),
            GamepadBinding(
                name=f"{self.name}_bucket_tilt_trigger_right",
                callback=lambda data, key="rt": trigger_callback(data, key),
                axis=Gamepad.Axis.RightTrigger,
            ),
            GamepadBinding(
                name=f"{self.name}_bucket_rot_left_bumper",
                callback=lambda data, key="lb": bumper_callback(data, key),
                button=Gamepad.Button.LeftBumper,
            ),
            GamepadBinding(
                name=f"{self.name}_bucket_rot_right_bumper",
                callback=lambda data, key="rb": bumper_callback(data, key),
                button=Gamepad.Button.RightBumper,
            ),
        ]

    def reset(self) -> None:
        self._last_cmd = dict.fromkeys(self._last_cmd, 0.0)
        self._state.update(lt=0.0, rt=0.0, lb=False, rb=False)

    def _update_bucket_tilt(self) -> None:
        value = (self._state["lt"] - self._state["rt"]) * self.vel_scale
        self.robot.set_joint_velocity_target(
            {"bucket_right_tilt_prismatic_joint": value}
        )
        self._last_cmd["bucket_right_tilt_prismatic_joint"] = value

    def _update_bucket_rot(self) -> None:
        value = (self._state["rb"] - self._state["lb"]) * self.vel_scale
        self.robot.set_joint_velocity_target(
            {
                "bucket_rot_hinge_joint": value,
            }
        )
        self._last_cmd["bucket_rot_hinge_joint"] = value


class ExcavatorDriveGamepadController(ExcavatorGamepadBase):
    """Gamepad control for tracked driving only.

    Mapping:
    - Left trigger: left track speed
    - Right trigger: right track speed
    """

    def __init__(
        self,
        robot: KomatsuExcavator,
        deadzone: float = 0.1,
        speed_scale: float = 1.5,
    ):
        super().__init__(robot, deadzone, speed_scale)
        self.name = "drive"
        self._state: dict[str, float] = {"left_trigger": 0.0, "right_trigger": 0.0}
        self._last_cmd = {"v_left": 0.0, "v_right": 0.0}

        self._register = self._create_register()
        self.reset()

    def _create_register(self) -> list[GamepadBinding]:
        def send_track_command(data: Any, side: str) -> None:
            value = self._apply_deadzone(data.value) * self.vel_scale
            self.robot.joint_interface.signals.send(f"track_{side}_velocity_input", value)
            self._state[f"{side}_trigger"] = data.value
            self._last_cmd[f"v_{side}"] = value

        return [
            GamepadBinding(
                name=f"{self.name}_left_trigger",
                callback=lambda data, side="left": send_track_command(data, side),
                axis=Gamepad.Axis.LeftTrigger,
            ),
            GamepadBinding(
                name=f"{self.name}_right_trigger",
                callback=lambda data, side="right": send_track_command(data, side),
                axis=Gamepad.Axis.RightTrigger,
            ),
        ]

    def reset(self) -> None:
        self._last_cmd = dict.fromkeys(self._last_cmd, 0.0)
        self._state.update(left_trigger=0.0, right_trigger=0.0)


class GamepadControl:
    """Gamepad controller that combines one for the arm and one for the drive."""

    def __init__(
        self,
        arm_control: ExcavatorArmGamepadController,
        driver_control: ExcavatorDriveGamepadController,
    ):
        self.arm_control = arm_control
        self.drive_control = driver_control

        self.arm_control.activate()
        self.drive_control.deactivate()
        self._pending_toggle = False

        self._last_cmd: dict[str, float] = {
            **self.arm_control.last_cmd,
            **self.drive_control.last_cmd,
        }

        Gamepad.bind(
            name="controller_switch",
            button=Gamepad.Button.X,
            callback=self.switch,
        )

    def switch(self, data) -> None:
        if not data.isKeyDown:
            return
        # Defer callback rebinding to avoid mutating callback dictionaries
        # while AGX is iterating them.
        self._pending_toggle = not self._pending_toggle

    def _apply_pending_toggle(self) -> None:
        if not self._pending_toggle:
            return
        self._pending_toggle = False
        if self.arm_control.is_active:
            self.arm_control.deactivate()
            self.drive_control.activate()
        else:
            self.drive_control.deactivate()
            self.arm_control.activate()

    @property
    def last_cmd(self) -> dict[str, float]:
        self._apply_pending_toggle()
        self._last_cmd.update(self.arm_control.last_cmd)
        self._last_cmd.update(self.drive_control.last_cmd)
        return self._last_cmd
