from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, Sequence, override

import agx

from agxcave.agxenvs.managers.action_manager import ActionTerm
from agxcave.agxenvs.mdp.actions.task_space_actions import TaskSpaceAction
from agxcave.agxenvs.utils import agx_math

if TYPE_CHECKING:
    from .control import MappingContext
    from .mapping_cfg import MappingCfg, PoseMappingCfg, PositionMappingCfg, ScaleModifierMappingCfg


class Mapping(ABC):
    """Base class for mapping inputs to actions."""

    scaling: ClassVar[float] = 1.0
    """Baseline scale factor used by all mappings."""

    # FIXME: Why can I not use the type hint `cfg: MappingCfg` here?
    def __init__(self, cfg, name: str, context, action: ActionTerm | None = None) -> None:
        self.cfg: MappingCfg = cfg
        self.name = name
        self._context: MappingContext = context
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
        raise NotImplementedError()


class ActionMapping(Mapping):
    """Base class for mapping inputs to actions."""

    @property
    @abstractmethod
    def values(self) -> Sequence[float]:
        raise NotImplementedError()


class ScalarMapping(ActionMapping):
    """Base class for mapping an input to a scalar."""


class PositionMapping(ActionMapping):
    """Base class for mapping inputs to a task-space position action."""

    @override
    def _initialize_impl(self) -> None:
        self.cfg: PositionMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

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
        mapped_position = agx.Vec3(self._x.values[0], self._y.values[0], self._z.values[0])

        assert isinstance(self._action, TaskSpaceAction)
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


class PoseMapping(ActionMapping):
    """Base class for mapping inputs to a task-space pose action."""

    @override
    def _initialize_impl(self) -> None:
        self.cfg: PoseMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self._pos_x = self.cfg.pos_x.class_type(self.cfg.pos_x, f"{self.name}_pos_x", self._context, self._action)
        self._pos_y = self.cfg.pos_y.class_type(self.cfg.pos_y, f"{self.name}_pos_y", self._context, self._action)
        self._pos_z = self.cfg.pos_z.class_type(self.cfg.pos_z, f"{self.name}_pos_z", self._context, self._action)

        self._rot_x = self.cfg.rot_x.class_type(self.cfg.rot_x, f"{self.name}_rot_x", self._context, self._action)
        self._rot_y = self.cfg.rot_y.class_type(self.cfg.rot_y, f"{self.name}_rot_y", self._context, self._action)
        self._rot_z = self.cfg.rot_z.class_type(self.cfg.rot_z, f"{self.name}_rot_z", self._context, self._action)

    @override
    def reset(self) -> None:
        self._pos_x.reset()
        self._pos_y.reset()
        self._pos_z.reset()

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
            f"pos_x: {self._pos_x.info}, pos_y: {self._pos_y.info}, pos_z: {self._pos_z.info}, "
            f"rot_x: {self._rot_x.info}, rot_y: {self._rot_y.info}, rot_z: {self._rot_z.info}"
        )

    def _compute_position_action(self):
        mapped_position = agx.Vec3(self._pos_x.values[0], self._pos_y.values[0], self._pos_z.values[0])

        assert isinstance(self._action, TaskSpaceAction)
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

    def _compute_rotation_action(self):
        mapped_rotation = agx.Vec3(self._rot_x.values[0], self._rot_y.values[0], self._rot_z.values[0])

        assert isinstance(self._action, TaskSpaceAction)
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


class ScaleModifierMapping(Mapping):
    """Base class for mapping an input to scale all mappings.

    This can be used to increase/decrease the sensitivity of device input, e.g.,
    pressing a button on a joystick toggles doubling the size of all mappings,
    temporarily increasing the speed of the joints of a robot arm.
    """

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        self.cfg: ScaleModifierMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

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

        Should be overloaded by polling-based subclasses.
        """

        return

    def _update(self, is_pressed: bool) -> None:
        """Updates the current state and applies scaling.

        Should be called by subclasses.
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
