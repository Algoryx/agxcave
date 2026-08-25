from __future__ import annotations

from abc import abstractmethod
import math
from typing import TYPE_CHECKING, Sequence, override

import agx
import numpy as np
from agxPythonModules.utils.callbacks import KeyboardCallback

from agxcave.agxenvs.managers.action_manager import ActionTerm
from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpaceAction
from agxcave.agxenvs.utils import agx_math
from ..mapping import TeleoperationMapping
from .keys import get_key_name

if TYPE_CHECKING:
    from .mapping_cfg import (
        KeyboardPoseMappingCfg,
        KeyboardPositionMappingCfg,
        KeyboardScalarKeyMappingCfg,
        KeyboardScaleModifierKeyMappingCfg,
    )

_scalar_scaling = 1.0
"""Global scaling affecting all scalar mappings, controlled by a modifier."""


class KeyboardMapping(TeleoperationMapping):
    """Base class for keyboard mapping."""

    @abstractmethod
    def bind_keys(self, mapping_name: str) -> None:
        raise NotImplementedError()


class KeyboardScalarKeyMapping(KeyboardMapping):
    @override
    def __init__(self, cfg: KeyboardScalarKeyMappingCfg, action: ActionTerm | None = None) -> None:
        super().__init__(cfg, action)

        self.cfg: KeyboardScalarKeyMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self.key_increase_name = get_key_name(self.cfg.key_increase)
        self.key_decrease_name = get_key_name(self.cfg.key_decrease)
        if self.key_increase_name is None:
            raise ValueError(f"Cannot assign unknown key {self.cfg.key_increase} as increase key")
        if self.key_decrease_name is None:
            raise ValueError(f"Cannot assign unknown key {self.cfg.key_decrease} as decrease key")

        self.reset()

    @override
    def reset(self) -> None:
        self._value = 0.0
        self._was_pressed = False

    @override
    def bind_keys(self, mapping_name: str) -> None:
        def increase_callback(event: KeyboardCallback.Data):
            self._update(event, should_increase=True)

        def decrease_callback(event: KeyboardCallback.Data):
            self._update(event, should_increase=False)

        KeyboardCallback.bind(
            name=f"keyboard_{mapping_name}_increase",
            key=self.cfg.key_increase,
            callback=increase_callback,
        )
        KeyboardCallback.bind(
            name=f"keyboard_{mapping_name}_decrease",
            key=self.cfg.key_decrease,
            callback=decrease_callback,
        )

    @property
    @override
    def values(self) -> Sequence[float]:
        return (self._value,)

    @property
    @override
    def info(self) -> str:
        return f"{self.key_decrease_name}/{self.key_increase_name}"

    def _update(self, event: KeyboardCallback.Data, should_increase: bool) -> None:
        if event.down:
            if not self._was_pressed:
                direction = +1.0 if should_increase else -1.0
                value_unclipped = self._value + direction * self.cfg.increment * _scalar_scaling
                min_value = self.cfg.min_value if self.cfg.min_value is not None else -math.inf
                max_value = self.cfg.max_value if self.cfg.max_value is not None else math.inf
                value_clipped = float(np.clip(value_unclipped, min_value, max_value))
                self._value = value_clipped
                self._was_pressed = True
        else:
            self._was_pressed = False


class KeyboardPositionMapping(KeyboardMapping):
    @override
    def __init__(self, cfg: KeyboardPositionMappingCfg, action: ActionTerm | None = None) -> None:
        super().__init__(cfg, action)

        self.cfg: KeyboardPositionMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]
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

    @override
    def bind_keys(self, mapping_name: str) -> None:
        self.x.bind_keys(f"{mapping_name}_x")
        self.y.bind_keys(f"{mapping_name}_y")
        self.z.bind_keys(f"{mapping_name}_z")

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


class KeyboardPoseMapping(KeyboardMapping):
    @override
    def __init__(self, cfg: KeyboardPoseMappingCfg, action: ActionTerm | None = None) -> None:
        super().__init__(cfg, action)

        self.cfg: KeyboardPoseMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]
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

    @override
    def bind_keys(self, mapping_name: str) -> None:
        self.pos_x.bind_keys(f"{mapping_name}_pos_x")
        self.pos_y.bind_keys(f"{mapping_name}_pos_y")
        self.pos_z.bind_keys(f"{mapping_name}_pos_z")

        self.rot_x.bind_keys(f"{mapping_name}_rot_x")
        self.rot_y.bind_keys(f"{mapping_name}_rot_y")
        self.rot_z.bind_keys(f"{mapping_name}_rot_z")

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


class KeyboardScaleModifierKeyMapping(KeyboardMapping):
    @override
    def __init__(self, cfg: KeyboardScaleModifierKeyMappingCfg, action: ActionTerm | None = None) -> None:
        super().__init__(cfg, action)

        self.cfg: KeyboardScaleModifierKeyMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self.key_increase_name = get_key_name(self.cfg.key)
        if self.key_increase_name is None:
            raise ValueError(f"Cannot assign unknown key {self.cfg.key} as modifier key")

        self.reset()

    @override
    def reset(self) -> None:
        self.is_active = False
        self.was_pressed = False

    @override
    def bind_keys(self, mapping_name: str) -> None:
        KeyboardCallback.bind(
            name=f"keyboard_{mapping_name}_increase",
            key=self.cfg.key,
            callback=self._update,
        )

    @property
    @override
    def values(self) -> Sequence[float]:
        # Modifiers have no corresponding action.
        return ()

    @property
    @override
    def info(self) -> str:
        match self.cfg.mode:
            case "hold":
                return f"Hold: {self.key_increase_name}"

            case "toggle":
                action = "disable" if self.is_active else "enable"
                return f"{action}: {self.key_increase_name}"

            case _:
                raise ValueError(f"Invalid mode: {self.cfg.mode}")

    def _update(self, event: KeyboardCallback.Data) -> None:
        global _scalar_scaling

        is_pressed = event.down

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
