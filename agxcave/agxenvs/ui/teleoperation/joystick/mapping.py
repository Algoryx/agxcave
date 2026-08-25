from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, override

import agx
import numpy as np

from agxcave.agxenvs.managers.action_manager import ActionTerm
from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpaceAction
from agxcave.agxenvs.ui.teleoperation.mapping_cfg import TeleoperationMappingCfg
from agxcave.agxenvs.utils import agx_math
from ..mapping import TeleoperationMapping
from .buttons import get_button_names

if TYPE_CHECKING:
    from ..mapping_cfg import TeleoperationMappingCfg
    from .mapping_cfg import (
        JoystickPoseMappingCfg,
        JoystickPositionMappingCfg,
        JoystickScalarAnalogMappingCfg,
        JoystickScalarButtonMappingCfg,
        JoystickScalarHatMappingCfg,
        JoystickScaleModifierButtonMappingCfg,
    )

# Only import pygame if Joystick is actually used for faster load time and to remove duplicate SDLApplication on macos
_pygame = None

_scalar_scaling = 1.0
"""Global scaling affecting all scalar mappings, controlled by a modifier."""


def _load_pygame():
    global _pygame
    if _pygame is None:
        import pygame

        _pygame = pygame
    return _pygame


class JoystickMapping(TeleoperationMapping):
    """Base class for joystick/gamepad mapping."""

    def __init__(self, cfg: TeleoperationMappingCfg, action: ActionTerm | None = None) -> None:
        super().__init__(cfg, action)

        pygame = _load_pygame()
        self._joystick = pygame.joystick.Joystick(0)


class JoystickScalarAnalogMapping(JoystickMapping):
    @override
    def __init__(self, cfg: JoystickScalarAnalogMappingCfg, action: ActionTerm | None = None) -> None:
        super().__init__(cfg, action)

        self.cfg: JoystickScalarAnalogMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        # XXX: Identify trigger by resting position. Assumes trigger is not held on start.
        self.is_trigger = self._joystick.get_axis(self.cfg.axis_id) < -0.9

    @override
    def reset(self) -> None:
        return

    @property
    @override
    def values(self) -> Sequence[float]:
        value_unscaled = self._joystick.get_axis(self.cfg.axis_id)

        if self.is_trigger:
            # Triggers range from -1 unpressed to 1 pressed. Remap to range [0, 1].
            value_unscaled = np.interp(value_unscaled, [-1.0, 1.0], [0.0, 1.0])
        else:
            # Thumbsticks don't always return to zero when released. Ignore too small deviations.
            if abs(value_unscaled) < self.cfg.thumbstick_deadzone:
                value_unscaled = 0.0

        direction = -1.0 if self.cfg.is_inverted else +1.0
        value_scaled = float(value_unscaled * direction * self.cfg.magnitude * _scalar_scaling)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        return f"Analog {self.cfg.axis_id}"


class JoystickScalarHatMapping(JoystickMapping):
    @override
    def __init__(self, cfg: JoystickScalarHatMappingCfg, action: ActionTerm | None = None) -> None:
        super().__init__(cfg, action)

        self.cfg: JoystickScalarHatMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self.hat_index = 0 if self.cfg.hat_axis == "x" else 1

    @override
    def reset(self) -> None:
        return

    @property
    @override
    def values(self) -> Sequence[float]:
        hat = self._joystick.get_hat(0)
        value_unscaled = hat[self.hat_index]
        value_scaled = float(value_unscaled * self.cfg.magnitude * _scalar_scaling)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        return f"D-Pad {self.cfg.hat_axis}"


class JoystickScalarButtonMapping(JoystickMapping):
    @override
    def __init__(self, cfg: JoystickScalarButtonMappingCfg, action: ActionTerm | None = None) -> None:
        super().__init__(cfg, action)

        self.cfg: JoystickScalarButtonMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self.reset()

    @override
    def reset(self) -> None:
        self.is_positive_active = False
        self.is_negative_active = False

    @property
    @override
    def values(self) -> Sequence[float]:
        was_positive_pressed = self.is_positive_active
        was_negative_pressed = self.is_negative_active
        is_positive_pressed = self._joystick.get_button(self.cfg.button_positive)
        is_negative_pressed = self._joystick.get_button(self.cfg.button_negative)
        if self.cfg.is_latching:
            self.is_positive_active = (is_positive_pressed or was_positive_pressed) and not is_negative_pressed
            self.is_negative_active = (is_negative_pressed or was_negative_pressed) and not is_positive_pressed
        else:
            self.is_positive_active = is_positive_pressed
            self.is_negative_active = is_negative_pressed

        # +1 if positive pressed, -1 if negative pressed, 0 if none/both
        value_unscaled = float(self.is_positive_active) - float(self.is_negative_active)
        value_scaled = float(value_unscaled * self.cfg.magnitude * _scalar_scaling)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        button_names = get_button_names()
        positive_name = button_names.get(self.cfg.button_positive) or self.cfg.button_positive
        negative_name = button_names.get(self.cfg.button_negative) or self.cfg.button_negative
        return f"{positive_name}/{negative_name}"


class JoystickPositionMapping(JoystickMapping):
    @override
    def __init__(self, cfg: JoystickPositionMappingCfg, action: ActionTerm | None = None) -> None:
        super().__init__(cfg, action)

        self.cfg: JoystickPositionMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]
        self._action: TaskSpaceAction  # pyright: ignore[reportIncompatibleVariableOverride]

        self.x = self.cfg.x.class_type(self.cfg.x)
        self.y = self.cfg.y.class_type(self.cfg.y)
        self.z = self.cfg.z.class_type(self.cfg.z)

        self.reset()

    @override
    def reset(self) -> None:
        self.x.reset()
        self.y.reset()
        self.z.reset()

    @property
    @override
    def values(self) -> Sequence[float]:
        return *self._compute_position_action(),

    @property
    @override
    def info(self) -> str:
        return f"x: {self.x.info}, y: {self.y.info}, z: {self.z.info}"

    def _compute_position_action(self):
        mapped_position = agx.Vec3(self.x.values[0], self.y.values[0], self.z.values[0])

        if self._action.cfg.use_relative_targets:
            target_position = mapped_position
        else:
            action_scale = self._action.cfg.scale
            scale = agx.Vec3(*action_scale[:3]) if isinstance(action_scale, tuple) else agx.Vec3(action_scale)

            _, current_position = self._action.get_current_pose_b()
            current_position = agx.Vec3(
                current_position.x() / scale.x(),
                current_position.y() / scale.y(),
                current_position.z() / scale.z()
            )
            target_position = current_position + mapped_position

        return target_position



class JoystickPoseMapping(JoystickMapping):
    @override
    def __init__(self, cfg: JoystickPoseMappingCfg, action: ActionTerm | None = None) -> None:
        super().__init__(cfg, action)

        self.cfg: JoystickPoseMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]
        self._action: TaskSpaceAction  # pyright: ignore[reportIncompatibleVariableOverride]

        self.pos_x = self.cfg.pos_x.class_type(self.cfg.pos_x)
        self.pos_y = self.cfg.pos_y.class_type(self.cfg.pos_y)
        self.pos_z = self.cfg.pos_z.class_type(self.cfg.pos_z)

        self.rot_x = self.cfg.rot_x.class_type(self.cfg.rot_x)
        self.rot_y = self.cfg.rot_y.class_type(self.cfg.rot_y)
        self.rot_z = self.cfg.rot_z.class_type(self.cfg.rot_z)

        self.reset()

    @override
    def reset(self) -> None:
        self.pos_x.reset()
        self.pos_y.reset()
        self.pos_z.reset()

        self.rot_x.reset()
        self.rot_y.reset()
        self.rot_z.reset()

    @property
    @override
    def values(self) -> Sequence[float]:
        return *self._compute_position_action(), *self._compute_rotation_action()

    @property
    @override
    def info(self) -> str:
        return (
            f"pos_x: {self.pos_x.info}, pos_y: {self.pos_y.info}, pos_z: {self.pos_z.info}, "
            f"rot_x: {self.rot_x.info}, rot_y: {self.rot_y.info}, rot_z: {self.rot_z.info}"
        )

    def _compute_position_action(self):
        mapped_position = agx.Vec3(self.pos_x.values[0], self.pos_y.values[0], self.pos_z.values[0])

        if self._action.cfg.use_relative_targets:
            target_position = mapped_position
        else:
            action_scale = self._action.cfg.scale
            scale = agx.Vec3(*action_scale[:3]) if isinstance(action_scale, tuple) else agx.Vec3(action_scale)

            _, current_position = self._action.get_current_pose_b()
            current_position = agx.Vec3(
                current_position.x() / scale.x(),
                current_position.y() / scale.y(),
                current_position.z() / scale.z()
            )
            target_position = current_position + mapped_position

        return target_position

    def _compute_rotation_action(self):
        mapped_rotation = agx.Vec3(self.rot_x.values[0], self.rot_y.values[0], self.rot_z.values[0])

        if self._action.cfg.use_relative_targets:
            target_rotation = mapped_rotation
        else:
            action_scale = self._action.cfg.scale
            scale = agx.Vec3(*action_scale[3:]) if isinstance(action_scale, tuple) else agx.Vec3(action_scale)

            # Part 1 of scaling. End result is that only the current rotation is scaled.
            mapped_rotation = agx.Vec3(
                mapped_rotation.x() * scale.x(),
                mapped_rotation.y() * scale.y(),
                mapped_rotation.z() * scale.z()
            )
            mapped_quaternion = agx_math.quat_from_angle_axis(mapped_rotation)

            current_rotation, _ = self._action.get_current_pose_b()
            target_quaternion = mapped_quaternion * current_rotation
            target_angle, target_axis = agx_math.angle_axis_from(target_quaternion)
            target_rotation = target_angle * target_axis
            # Part 2 of scaling. End result is that only the current rotation is scaled.
            target_rotation = agx.Vec3(
                target_rotation.x() / scale.x(),
                target_rotation.y() / scale.y(),
                target_rotation.z() / scale.z()
            )

        return target_rotation


class JoystickScaleModifierButtonMapping(JoystickMapping):
    @override
    def __init__(self, cfg: JoystickScaleModifierButtonMappingCfg) -> None:
        super().__init__(cfg)

        self.cfg: JoystickScaleModifierButtonMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self.reset()

    @override
    def reset(self) -> None:
        self.is_active = False
        self.was_pressed = False

    @property
    @override
    def values(self) -> Sequence[float]:
        global _scalar_scaling

        is_pressed = self._joystick.get_button(self.cfg.button)

        match self.cfg.mode:
            case "hold":
                self.is_active = is_pressed

            case "toggle":
                if is_pressed and not self.was_pressed:
                    self.is_active = not self.is_active

            case _:
                raise ValueError(f"Invalid mode: {self.cfg.mode}")

        _scalar_scaling = self.cfg.scaling if self.is_active else 1.0

        self.was_pressed = is_pressed

        # Modifiers have no corresponding action.
        return ()

    @property
    @override
    def info(self) -> str:
        button_name = str(get_button_names().get(self.cfg.button) or self.cfg.button)

        match self.cfg.mode:
            case "hold":
                return f"Hold: {button_name}"

            case "toggle":
                action = "disable" if self.is_active else "enable"
                return f"{action}: {button_name}"

            case _:
                raise ValueError(f"Invalid mode: {self.cfg.mode}")
