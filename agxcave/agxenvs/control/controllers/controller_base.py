from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ..joint import Joint, JointState

if TYPE_CHECKING:
    from .controller_base_cfg import JointControllerBaseCfg


class JointControllerBase(ABC):
    _target: JointState

    def __init__(
        self,
        cfg: JointControllerBaseCfg,
        joint: Joint,
        signal_alias: str,
    ):
        self._cfg = cfg
        self.joint = joint
        self.signal_alias = signal_alias

        self._target = JointState(velocity=0.0)

    @property
    def target(self) -> JointState:
        return self._target

    @property
    def cfg(self) -> JointControllerBaseCfg:
        return self._cfg

    def set_target(
        self,
        *,
        position: float | None = None,
        velocity: float | None = None,
        effort: float | None = None,
        replace: bool = True,
    ) -> None:
        if replace:
            self._target = JointState()
        if position is not None:
            self._target.position = position
        if velocity is not None:
            self._target.velocity = velocity
        if effort is not None:
            self._target.effort = effort

    @abstractmethod
    def reset(self):
        """Reset the internals within the group."""
        raise NotImplementedError

    @abstractmethod
    def compute(self) -> float:
        """Process the actuator group actions and compute the articulation actions.

        It computes the articulation actions based on the actuator model type

        Args:
            control_action: The joint action instance comprising of the desired joint positions,
                joint velocities and (feed-forward) joint efforts.
            joint_pos: The current joint positions of the joints in the group.
            joint_vel: The current joint velocities of the joints in the group.

        Returns:
            The computed desired joint position, velocity, or effort command.
        """
        raise NotImplementedError
