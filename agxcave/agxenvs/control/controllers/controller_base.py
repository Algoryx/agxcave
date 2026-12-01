from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum, auto
from typing import TYPE_CHECKING

from ..joint import Joint, JointState

if TYPE_CHECKING:
    from .controller_base_cfg import JointControllerBaseCfg


class CommandMode(Enum):
    POSITION = auto()
    VELOCITY = auto()
    EFFORT = auto()


class JointControllerBase(ABC):
    _RESET_TARGET_FACTORIES: dict[CommandMode, Callable[[Joint], JointState]] = {
        CommandMode.POSITION: lambda joint: JointState(position=joint.position),
        CommandMode.VELOCITY: lambda _joint: JointState(velocity=0.0),
        CommandMode.EFFORT: lambda _joint: JointState(effort=0.0),
    }
    cfg: JointControllerBaseCfg
    _target: JointState

    def __init__(
        self,
        cfg: JointControllerBaseCfg,
        joint: Joint,
        signal_alias: str,
        command_mode: CommandMode,
    ):
        cfg.validate()
        self.cfg = cfg
        self.joint = joint
        self.signal_alias = signal_alias
        self._command_mode = command_mode

        self._target = self._RESET_TARGET_FACTORIES[self.command_mode](self.joint)

    @property
    def target(self) -> JointState:
        return self._target

    @property
    def command_mode(self) -> CommandMode:
        return self._command_mode

    def set_target(
        self,
        *,
        position: float | None = None,
        velocity: float | None = None,
        effort: float | None = None,
    ) -> None:
        """Submit joint target updates."""
        if position is not None:
            self._target.position = position
        if velocity is not None:
            self._target.velocity = velocity
        if effort is not None:
            self._target.effort = effort

    def reset(self) -> None:
        self._target = self._RESET_TARGET_FACTORIES[self.command_mode](self.joint)

    @abstractmethod
    def compute(self) -> float:
        """Compute the actuator command."""
        raise NotImplementedError

    def on_simulation_time_changed(self, time_shift: float) -> None:
        """Handle a clock change outside physics stepping, in seconds.

        `time_shift` is defined as new time minus old time.
        """
