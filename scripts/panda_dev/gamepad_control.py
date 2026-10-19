from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Callable

import agxSDK
import numpy as np
from agxPythonModules.utils.callbacks import GamepadCallback as Gamepad
from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.assets import Articulation

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class GamepadBinding:
    name: str
    callback: Callable[[Any], None]
    axis: Gamepad.Axis | None = None
    button: Gamepad.Button | None = None


class PandaGamepadController(agxSDK.StepEventListener):
    """Incremental joint-position control for the Franka arm."""

    _JOINTS = (
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7",
        "panda_finger_joint1",
        "panda_finger_joint2",
    )

    _AXIS_JOINT_MAP = (
        ("joint1_axis", Gamepad.Axis.LeftHorizontal, "panda_joint1", 1.0),
        ("joint2_axis", Gamepad.Axis.LeftVertical, "panda_joint2", -1.0),
        ("joint3_axis", Gamepad.Axis.RightHorizontal, "panda_joint3", 1.0),
        ("joint4_axis", Gamepad.Axis.RightVertical, "panda_joint4", -1.0),
    )

    def __init__(
        self,
        robot: Articulation,
        deadzone: float = 0.1,
        position_rate_scale: float = 0.8,
    ):
        super().__init__(agxSDK.StepEventListener.PRE_STEP)
        simulation().add(self)

        self.robot = robot
        self.deadzone = deadzone
        self.position_rate_scale = position_rate_scale
        self.is_active = False
        self.name = "panda_arm"

        self._axis_state: dict[str, float] = {joint: 0.0 for joint in self._JOINTS}
        self._trigger_state = {
            "joint5_positive": 0.0,
            "joint5_negative": 0.0,
        }
        self._button_state = {
            "joint6_positive": False,
            "joint6_negative": False,
            "joint7_positive": False,
            "joint7_negative": False,
            "gripper_positive": False,
            "gripper_negative": False,
        }
        self._target_positions = self.robot.joint_interface.positions(self._JOINTS)
        self._joint_limits = self.robot.joint_interface.joint_range_limits(self._JOINTS)
        self._register = self._create_register()

        self.reset()

    @property
    def last_cmd(self) -> dict[str, float]:
        return dict(self._axis_state)

    @property
    def target_positions(self) -> dict[str, float]:
        return dict(self._target_positions)

    def activate(self) -> None:
        if self.is_active:
            return
        self.is_active = True
        for binding in self._register:
            Gamepad.bind(**asdict(binding))
        logger.info("Panda gamepad controller enabled.")

    def deactivate(self) -> None:
        if not self.is_active:
            return
        self.is_active = False
        for binding in self._register:
            Gamepad.unbind(binding.name)
        logger.info("Panda gamepad controller disabled.")

    def reset(self) -> None:
        self._axis_state = dict.fromkeys(self._JOINTS, 0.0)
        self._trigger_state.update(
            joint5_positive=0.0,
            joint5_negative=0.0,
        )
        self._button_state.update(
            joint6_positive=False,
            joint6_negative=False,
            joint7_positive=False,
            joint7_negative=False,
            gripper_positive=False,
            gripper_negative=False,
        )
        self._target_positions = self.robot.joint_interface.positions(self._JOINTS)
        self.robot.set_joint_position_target(self._target_positions)

    def pre(self, time: float) -> None:
        if not self.is_active:
            return

        dt = simulation().getTimeStep()
        updated_targets: dict[str, float] = {}

        for joint in self._JOINTS:
            delta = self._axis_state[joint] * self.position_rate_scale * dt
            if delta == 0.0:
                continue

            lower, upper = self._joint_limits[joint]
            next_target = float(np.clip(self._target_positions[joint] + delta, lower, upper))
            self._target_positions[joint] = next_target
            updated_targets[joint] = next_target

        if updated_targets:
            self.robot.set_joint_position_target(updated_targets)

    def _create_register(self) -> list[GamepadBinding]:
        def axis_callback(data: Any, joint: str, sign: float) -> None:
            self._axis_state[joint] = self._apply_deadzone(data.value) * sign

        def trigger_callback(data: Any, direction: str) -> None:
            self._trigger_state[f"joint5_{direction}"] = self._apply_deadzone(data.value)
            self._axis_state["panda_joint5"] = (
                self._trigger_state["joint5_positive"] - self._trigger_state["joint5_negative"]
            )

        def bumper_callback(data: Any, direction: str) -> None:
            self._button_state[f"joint6_{direction}"] = data.down
            self._axis_state["panda_joint6"] = float(
                self._button_state["joint6_positive"] - self._button_state["joint6_negative"]
            )

        def button_callback(data: Any, direction: str) -> None:
            self._button_state[f"joint7_{direction}"] = data.down
            self._axis_state["panda_joint7"] = float(
                self._button_state["joint7_positive"] - self._button_state["joint7_negative"]
            )

        def gripper_callback(data: Any, direction: str) -> None:
            self._button_state[f"gripper_{direction}"] = data.down
            value = float(self._button_state["gripper_positive"] - self._button_state["gripper_negative"])
            self._axis_state["panda_finger_joint1"] = value
            self._axis_state["panda_finger_joint2"] = value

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
                name=f"{self.name}_joint5_negative",
                callback=lambda data, direction="negative": trigger_callback(data, direction),
                axis=Gamepad.Axis.LeftTrigger,
            ),
            GamepadBinding(
                name=f"{self.name}_joint5_positive",
                callback=lambda data, direction="positive": trigger_callback(data, direction),
                axis=Gamepad.Axis.RightTrigger,
            ),
            GamepadBinding(
                name=f"{self.name}_joint6_negative",
                callback=lambda data, direction="negative": bumper_callback(data, direction),
                button=Gamepad.Button.LeftBumper,
            ),
            GamepadBinding(
                name=f"{self.name}_joint6_positive",
                callback=lambda data, direction="positive": bumper_callback(data, direction),
                button=Gamepad.Button.RightBumper,
            ),
            GamepadBinding(
                name=f"{self.name}_joint7_negative",
                callback=lambda data, direction="negative": button_callback(data, direction),
                button=Gamepad.Button.A,
            ),
            GamepadBinding(
                name=f"{self.name}_joint7_positive",
                callback=lambda data, direction="positive": button_callback(data, direction),
                button=Gamepad.Button.Y,
            ),
            GamepadBinding(
                name=f"{self.name}_gripper_negative",
                callback=lambda data, direction="negative": gripper_callback(data, direction),
                button=Gamepad.Button.X,
            ),
            GamepadBinding(
                name=f"{self.name}_gripper_positive",
                callback=lambda data, direction="positive": gripper_callback(data, direction),
                button=Gamepad.Button.B,
            ),
        ]

    def _apply_deadzone(self, value: float) -> float:
        return 0.0 if abs(value) < self.deadzone else value
