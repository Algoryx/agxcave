from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Generic, Sequence, TypeVar, override

import agx

from agxcave.agxenvs.managers.action_manager import ActionTerm
from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpaceAction
from agxcave.agxenvs.utils import agx_math

if TYPE_CHECKING:
    from .control import MappingContext
    from .mapping_cfg import (
        ActionMappingCfg,
        MappingCfg,
        PoseActionMappingCfg,
        PositionActionMappingCfg,
        ScalarActionMappingCfg,
        ScaleModifierMappingCfg,
    )

# Covariant generics types, used to create generic classes. The generics are
# used to be able to specialize variable types in subclasses of the class that
# instantiates the variable, in this case the config and context. The
# inheritance structure demands the generics to be covariant which require the
# classes to not have mutable state, which is why `cfg` is a property. The
# alternative is overriding type hints, but that creates Pyright errors.
MappingCfgT_co = TypeVar("MappingCfgT_co", bound="MappingCfg", covariant=True)
ActionMappingCfgT_co = TypeVar("ActionMappingCfgT_co", bound="ActionMappingCfg", covariant=True)
ScalarMappingCfgT_co = TypeVar("ScalarMappingCfgT_co", bound="ScalarActionMappingCfg", covariant=True)
PositionMappingCfgT_co = TypeVar("PositionMappingCfgT_co", bound="PositionActionMappingCfg[Any]", covariant=True)
PoseMappingCfgT_co = TypeVar("PoseMappingCfgT_co", bound="PoseActionMappingCfg[Any]", covariant=True)
ScaleModifierMappingCfgT_co = TypeVar("ScaleModifierMappingCfgT_co", bound="ScaleModifierMappingCfg", covariant=True)

MappingContextT_co = TypeVar("MappingContextT_co", bound="MappingContext", covariant=True)


class Mapping(ABC, Generic[MappingCfgT_co, MappingContextT_co]):
    """Base class for mapping device inputs."""

    def __init__(
        self, cfg: MappingCfgT_co, name: str, context: MappingContextT_co, action: ActionTerm | None = None
    ) -> None:
        self._cfg = cfg
        self.name = name
        self._context = context
        self._action = action

        self._initialize_impl()
        self.reset()

    @property
    def cfg(self) -> MappingCfgT_co:
        return self._cfg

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


class ActionMapping(Mapping[ActionMappingCfgT_co, MappingContextT_co]):
    """Base class for mapping inputs to actions."""

    @property
    @abstractmethod
    def values(self) -> Sequence[float]:
        """Mapping outputs, to be applied to the action vector."""
        raise NotImplementedError()


class ScalarActionMapping(ActionMapping[ScalarMappingCfgT_co, MappingContextT_co]):
    """Base class for mapping an input to a scalar action."""


class PositionActionMapping(ActionMapping[PositionMappingCfgT_co, MappingContextT_co]):
    """Base class for mapping inputs to a task-space position action.

    Device input is handled by scalar mappings and translated into either a
    relative or absolute position, depending on how the action is configured.
    Device-specific subclasses need not re-implement this logic.
    """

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

        if self._action.cfg.use_relative_targets:
            target_position = mapped_position
        else:
            action_scale = self._action.cfg.scale
            scale = agx.Vec3(*action_scale[:3]) if isinstance(action_scale, tuple) else agx.Vec3(action_scale)

            _, current_position = self._action.get_current_pose_b()
            current_position = agx.Vec3(
                current_position.x() / scale.x(), current_position.y() / scale.y(), current_position.z() / scale.z()
            )
            target_position = current_position + mapped_position

        return target_position


class PoseActionMapping(PositionActionMapping[PoseMappingCfgT_co, MappingContextT_co]):
    """Base class for mapping inputs to a task-space pose action.

    Extends the position mapping with three rotational degrees of freedom.
    """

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
            current_rotation, _ = self._action.get_current_pose_b()
            target_quaternion = mapped_quaternion * current_rotation
            target_angle, target_axis = agx_math.angle_axis_from(target_quaternion)
            target_rotation = target_angle * target_axis
            # Part 2 of scaling. End result is that only the current rotation is scaled.
            target_rotation = agx.Vec3(
                target_rotation.x() / scale.x(), target_rotation.y() / scale.y(), target_rotation.z() / scale.z()
            )

        return target_rotation


class ScaleModifierMapping(Mapping[ScaleModifierMappingCfgT_co, MappingContextT_co]):
    """Base class for mapping an input to scale all mappings.

    This can be used to increase/decrease the sensitivity of device input, e.g.,
    pressing a button on a joystick toggles doubling the size of all mappings,
    temporarily increasing the speed of the joints of a robot arm.
    """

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
