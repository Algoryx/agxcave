from typing import Mapping, Literal
import logging
from collections.abc import Iterable

from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.control.signals import Signals
from agxcave.agxenvs.control.joint import JointGroup
from agxcave.agxenvs.control.joint_builder import build_joint_group
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg


logger = logging.getLogger(__name__)


class JointInterface:
    def __init__(self, articulation: Articulation) -> None:
        self._articulation = articulation
        self._cfg: ArticulationCfg = self._articulation.cfg

        self.signals = Signals(articulation.openplx_result, self._cfg.plx_cfg.signal_interface_name)

        self._joints: dict[str, JointGroup] = {
            name: build_joint_group(simulation(), articulation, name, self.signals)
            for name in self._cfg.joint_names
        }

    @property
    def joints(self) -> Mapping[str, JointGroup]:
        return self._joints

    def send_actuation(self, joint_action: Mapping[str, float]) -> None:
        for jname, value in joint_action.items():
            joint: JointGroup | None = self.joints.get(jname)
            if joint is None:
                raise KeyError(f"Joint with name {jname!r} not in Control Interface")
            for aj in joint.actuated_joints:
                self.signals.send(aj.signal_alias, float(aj.sign * value))

    def joint_positions(
        self,
        joint_names: Iterable[str],
        prefer: Literal["hinge", "prismatic"] = "prismatic",
    ) -> dict[str, float]:
        return {jname: self.joints[jname].joint_position(prefer=prefer) for jname in joint_names}

    def joint_velocities(
        self,
        joint_names: Iterable[str],
        prefer: Literal["hinge", "prismatic"] = "prismatic",
    ) -> dict[str, float]:
        return {jname: self.joints[jname].joint_velocity(prefer=prefer) for jname in joint_names}

    def joint_effort(
        self,
        joint_names: Iterable[str],
    ) -> dict[str, float]:
        return {jname: self.joints[jname].joint_effort() for jname in joint_names}

    def joint_effort_limits(
        self,
        joint_names: Iterable[str],
    ) -> dict[str, tuple[float, float]]:
        return {jname: self.joints[jname].joint_effort_limit for jname in joint_names}
