from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Sequence, override

import agx

from agxcave.agxenvs.managers.action_manager import ActionTerm
from agxcave.agxenvs.mdp.actions.boom_tip_actions import BoomTipPositionAction, BoomTipVelocityAction
from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpaceAction
from agxcave.agxenvs.utils import agx_math

if TYPE_CHECKING:
    from .control import MappingContext
    from .mapping_cfg import (
        MappingCfg,
        BinaryActionMappingCfg,
        CylindricalActionMappingCfg,
        PoseActionMappingCfg,
        PositionActionMappingCfg,
        ScaleModifierMappingCfg,
    )


class Mapping(ABC):
    """Base class for mapping device inputs."""

    cfg: MappingCfg
    _context: MappingContext

    def __init__(self, cfg: MappingCfg, name: str, context: MappingContext, action: ActionTerm | None = None) -> None:
        self.cfg = cfg
        self.name = name
        self._context = context
        self._action = action

        self._initialize_impl()
        self.reset()

    def _initialize_impl(self) -> None:
        """Initializes mapping.

        The use of a separate initialize function allows subclasses to override
        it and initialize before reset() is called from the base class __init__().
        """

        return

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError()

    @property
    @abstractmethod
    def info(self) -> str:
        """Returns help information for display.

        Should include which inputs are bound, and optionally information about
        the state of the inputs.
        """

        raise NotImplementedError()


class ActionMapping(Mapping):
    """Base class for mapping inputs to actions."""

    @property
    @abstractmethod
    def values(self) -> Sequence[float]:
        """Mapping outputs, to be applied to the action vector."""
        raise NotImplementedError()


class ScalarActionMapping(ActionMapping):
    """Base class for mapping an input to a scalar action."""


class BinaryActionMapping(ActionMapping):
    """Toggle -1/+1 commands independently of scale modifiers.

    Start at the configured initial value and invert on each new press.
    Holding or releasing the input retains the command. Reset restores the
    configured initial value.
    """

    cfg: BinaryActionMappingCfg

    def _initialize_impl(self) -> None:
        self.cfg.validate()

    @override
    def reset(self) -> None:
        self._value = float(self.cfg.initial_value)
        self._was_pressed = False

    @property
    @override
    def values(self) -> Sequence[float]:
        return (self._value,)

    def _set_toggle_input(self, down: bool) -> None:
        if down and not self._was_pressed:
            self._value = -self._value
        self._was_pressed = down


class PositionActionMapping(ActionMapping):
    """Base class for mapping inputs to a task-space position action.

    Device input is handled by scalar mappings and translated into either a
    relative or absolute position, depending on how the action is configured.
    Device-specific subclasses need not re-implement this logic.
    """

    cfg: PositionActionMappingCfg

    @override
    def _initialize_impl(self) -> None:
        self._action: TaskSpaceAction

        self._x = self.cfg.x.class_type(self.cfg.x, f"{self.name}_x", self._context, self._action)
        self._y = self.cfg.y.class_type(self.cfg.y, f"{self.name}_y", self._context, self._action)
        self._z = self.cfg.z.class_type(self.cfg.z, f"{self.name}_z", self._context, self._action)

    @override
    def reset(self) -> None:
        self._x.reset()
        self._y.reset()
        self._z.reset()

    @property
    @override
    def values(self) -> Sequence[float]:
        return (*self._compute_position_action(),)

    @property
    @override
    def info(self) -> str:
        return f"x: {self._x.info}, y: {self._y.info}, z: {self._z.info}"

    def _compute_position_action(self):
        """Computes the position action given device inputs.

        The mapped position is relative and the action does not use relative
        targets, the current pose is used to construct an absolute position.
        """

        mapped_position = agx.Vec3(self._x.values[0], self._y.values[0], self._z.values[0])

        if self._action.cfg.command_type in ("linear_velocity", "twist"):
            return mapped_position

        if self._action.cfg.use_relative_targets:
            target_position = mapped_position
        else:
            action_scale = self._action.cfg.scale
            scale = agx.Vec3(*action_scale[:3]) if isinstance(action_scale, tuple) else agx.Vec3(action_scale)

            _, current_position = self._action._chain.compute_FK_b(q=self._action._get_current_q())
            current_position = agx.Vec3(
                current_position.x() / scale.x(), current_position.y() / scale.y(), current_position.z() / scale.z()
            )
            target_position = current_position + mapped_position

        return target_position


class CylindricalActionMapping(ActionMapping):
    """Map scalar inputs to cylindrical position offsets or velocities.

    For absolute position actions, add the measured cylindrical position in
    unscaled action units. Theta is the slew joint coordinate.
    """

    cfg: CylindricalActionMappingCfg

    @override
    def _initialize_impl(self) -> None:
        self._action: BoomTipPositionAction | BoomTipVelocityAction
        if not isinstance(self._action, (BoomTipPositionAction, BoomTipVelocityAction)):
            raise TypeError("CylindricalActionMapping requires a boom-tip position or velocity action.")
        self._r = self.cfg.r.class_type(self.cfg.r, f"{self.name}_r", self._context, self._action)
        self._theta = self.cfg.theta.class_type(self.cfg.theta, f"{self.name}_theta", self._context, self._action)
        self._z = self.cfg.z.class_type(self.cfg.z, f"{self.name}_z", self._context, self._action)

    @override
    def reset(self) -> None:
        self._r.reset()
        self._theta.reset()
        self._z.reset()

    @property
    @override
    def values(self) -> Sequence[float]:
        mapped = self._r.values[0], self._theta.values[0], self._z.values[0]
        if isinstance(self._action, BoomTipVelocityAction) or self._action.cfg.use_relative_targets:
            return mapped

        current = self._action.current_cylindrical_position
        action_scale = self._action.cfg.scale
        scale = action_scale if isinstance(action_scale, tuple) else (action_scale,) * 3
        return tuple(value / factor + offset for value, factor, offset in zip(current, scale, mapped, strict=True))

    @property
    @override
    def info(self) -> str:
        return f"r: {self._r.info}, theta: {self._theta.info}, z: {self._z.info}"


class PoseActionMapping(PositionActionMapping):
    """Base class for mapping inputs to a task-space pose action.

    Extends the position mapping with three rotational degrees of freedom.
    """

    cfg: PoseActionMappingCfg

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        self._rot_x = self.cfg.rot_x.class_type(self.cfg.rot_x, f"{self.name}_rot_x", self._context, self._action)
        self._rot_y = self.cfg.rot_y.class_type(self.cfg.rot_y, f"{self.name}_rot_y", self._context, self._action)
        self._rot_z = self.cfg.rot_z.class_type(self.cfg.rot_z, f"{self.name}_rot_z", self._context, self._action)

    @override
    def reset(self) -> None:
        super().reset()

        self._rot_x.reset()
        self._rot_y.reset()
        self._rot_z.reset()

    @property
    @override
    def values(self) -> Sequence[float]:
        return *self._compute_position_action(), *self._compute_rotation_action()

    @property
    @override
    def info(self) -> str:
        return (
            f"pos_x: {self._x.info}, pos_y: {self._y.info}, pos_z: {self._z.info}, "
            f"rot_x: {self._rot_x.info}, rot_y: {self._rot_y.info}, rot_z: {self._rot_z.info}"
        )

    def _compute_rotation_action(self):
        """Computes the rotation action given device inputs.

        The mapped rotation is relative and the action does not use relative
        targets, the current pose is used to construct an absolute rotation.
        """

        mapped_rotation = agx.Vec3(self._rot_x.values[0], self._rot_y.values[0], self._rot_z.values[0])

        if self._action.cfg.command_type == "twist":
            return mapped_rotation

        if self._action.cfg.use_relative_targets:
            target_rotation = mapped_rotation
        else:
            action_scale = self._action.cfg.scale
            scale = agx.Vec3(*action_scale[3:]) if isinstance(action_scale, tuple) else agx.Vec3(action_scale)

            # Part 1 of scaling. End result is that only the current rotation is scaled.
            mapped_rotation = agx.Vec3(
                mapped_rotation.x() * scale.x(), mapped_rotation.y() * scale.y(), mapped_rotation.z() * scale.z()
            )
            mapped_quaternion = agx_math.quat_from_angle_axis(mapped_rotation)
            current_rotation, _ = self._action._chain.compute_FK_b(q=self._action._get_current_q())
            target_quaternion = mapped_quaternion * current_rotation
            target_angle, target_axis = agx_math.angle_axis_from(target_quaternion)
            target_rotation = target_angle * target_axis
            # Part 2 of scaling. End result is that only the current rotation is scaled.
            target_rotation = agx.Vec3(
                target_rotation.x() / scale.x(), target_rotation.y() / scale.y(), target_rotation.z() / scale.z()
            )

        return target_rotation


class ScaleModifierMapping(Mapping):
    """Base class for mapping an input to scale all mappings.

    This can be used to increase/decrease the sensitivity of device input, e.g.,
    pressing a button on a joystick toggles doubling the size of all mappings,
    temporarily increasing the speed of the joints of a robot arm.
    """

    cfg: ScaleModifierMappingCfg

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        self.scale_index = self._context.register_scale_modifier()

    @override
    def reset(self) -> None:
        self._is_active = False
        self._was_pressed = False

    @property
    @override
    def info(self) -> str:
        match self.cfg.mode:
            case "hold":
                return f"Hold: {self._input_name}"

            case "toggle":
                action = "disable" if self._is_active else "enable"
                return f"{action}: {self._input_name}"

            case _:
                raise ValueError(f"Invalid mode: {self.cfg.mode}")

    def update(self) -> None:
        """Potentially updates the current state and applies scaling.

        Should be overloaded by polling-based device subclasses.
        """

        return

    def _update(self, is_pressed: bool) -> None:
        """Updates the current state and applies scaling.

        Should be called by all device subclasses when the input changes state,
        e.g., in `update` for polling-based devices or in a callback for
        callback-based devices.
        """

        match self.cfg.mode:
            case "hold":
                self._is_active = is_pressed

            case "toggle":
                if is_pressed and not self._was_pressed:
                    self._is_active = not self._is_active

            case _:
                raise ValueError(f"Invalid mode: {self.cfg.mode}")

        self._was_pressed = is_pressed

        self._context.scale_factors[self.scale_index] = self.cfg.scaling if self._is_active else 1.0

    @property
    @abstractmethod
    def _input_name(self) -> str:
        """Name of the input mapped to the modifier."""

        raise NotImplementedError()
