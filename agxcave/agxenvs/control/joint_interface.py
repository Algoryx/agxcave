from __future__ import annotations

from typing import TYPE_CHECKING, Sequence
import logging
import agxSDK
import agxOpenPLX
from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.control.signals import Signals
from agxcave.agxenvs.control.joint import Joint, JointType
from agxcave.agxenvs.control.joint_builder import build_joints
from agxcave.agxenvs.control.controller_builder import build_controllers
from .controllers import JointControllerBase

if TYPE_CHECKING:
    from agxcave.agxenvs.assets import Articulation
    from agxcave.agxenvs.assets import ArticulationCfg


logger = logging.getLogger(__name__)


class JointInterface(agxSDK.StepEventListener):
    def __init__(self, articulation: Articulation) -> None:
        self._closed = False
        super().__init__(agxSDK.StepEventListener.PRE_COLLIDE)
        self._sim = simulation()
        # Important to have prio before InputSignalListener so that
        # any signals are sent to the queue before it runs
        self._sim.add(self, agxOpenPLX.InputSignalListener.SEND_SIGNAL_PRIO)

        self._articulation = articulation
        self._cfg: ArticulationCfg = self._articulation.cfg

        self.signals = Signals(
            articulation.openplx_result,
            self._cfg.plx_cfg.signal_interface_name,
        )

        joints = build_joints(
            self._sim,
            articulation,
            self._cfg.joint_names,
            self._cfg.plx_cfg.read_mode,
        )

        self._joints = {j.name: j for j in joints}
        self._hinge_joints = {j.name: j for j in joints if j.kind is JointType.HINGE}
        self._prism_joints = {j.name: j for j in joints if j.kind is JointType.PRISMATIC}
        self._actuated_joints = {j.name: j for j in joints if j.constraints.actuator is not None}

        self._controllers = build_controllers(
            self.joints.values(),
            self.signals,
            self._cfg,
        )

    def __repr__(self) -> str:
        return (
            f"JointInterface("
            f"joints={len(self._joints)}, "
            f"actuated={len(self._actuated_joints)}, "
            f"controllers={len(self._controllers)})"
        )

    def preCollide(self, _t: float) -> None:
        if self._closed:
            return
        self._update()

    def close(self) -> None:
        if self._closed:
            return

        self._closed = True
        self._sim.removeEventListener(self)
        self.signals.close()
        self._controllers = {}
        self._joints = {}
        self._hinge_joints = {}
        self._prism_joints = {}
        self._actuated_joints = {}
        del self.signals
        del self._articulation
        del self._cfg
        del self._sim

    def _update(self) -> None:
        for controller in self._controllers.values():
            value = controller.compute()
            self.signals.send(controller.signal_alias, value)

    def reset(self) -> None:
        for controller in self._controllers.values():
            controller.reset()

    def position(
        self,
        name: str,
    ) -> float:
        return self.joints[name].position

    def velocity(
        self,
        name: str,
    ) -> float:
        return self.joints[name].velocity

    def positions(
        self,
        joint_names: Sequence[str],
    ) -> dict[str, float]:
        return {name: self.joints[name].position for name in joint_names}

    def velocities(
        self,
        joint_names: Sequence[str],
    ) -> dict[str, float]:
        return {name: self.joints[name].velocity for name in joint_names}

    def joint_efforts(
        self,
        joint_names: Sequence[str],
    ) -> dict[str, float]:
        return {name: self.actuated_joints[name].effort for name in joint_names}

    def joint_effort_limits(
        self,
        joint_names: Sequence[str],
    ) -> dict[str, tuple[float, float]]:
        return {name: self.actuated_joints[name].effort_limit for name in joint_names}

    def set_joint_effort_limits(
        self,
        new_limits: dict[str, tuple[float, float]],
    ) -> None:
        for name, limit in new_limits.items():
            self.actuated_joints[name].effort_limit = limit

    def joint_range_limits(
        self,
        joint_names: Sequence[str],
    ) -> dict[str, tuple[float, float]]:
        return {name: self.joints[name].range_limit for name in joint_names}

    def set_position_target(
        self,
        target: dict[str, float],
    ) -> None:
        for name, target_pos in target.items():
            self.controllers[name].set_target(position=target_pos)

    def set_velocity_target(
        self,
        target: dict[str, float],
    ) -> None:
        for name, target_vel in target.items():
            self.controllers[name].set_target(velocity=target_vel)

    def set_effort_target(
        self,
        target: dict[str, float],
    ) -> None:
        for name, target_effort in target.items():
            self.controllers[name].set_target(effort=target_effort)

    def lock_joints(
        self,
        joint_names: Sequence[str],
        enable: bool,
    ) -> None:
        for name in joint_names:
            self.joints[name].enable_lock(enable)

    @property
    def joints(self) -> dict[str, Joint]:
        return self._joints

    @property
    def hinge_joints(self) -> dict[str, Joint]:
        return self._hinge_joints

    @property
    def prismatic_joints(self) -> dict[str, Joint]:
        return self._prism_joints

    @property
    def actuated_joints(self) -> dict[str, Joint]:
        return self._actuated_joints

    @property
    def controllers(self) -> dict[str, JointControllerBase]:
        return self._controllers
