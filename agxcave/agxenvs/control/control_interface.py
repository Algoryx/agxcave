from typing import Mapping, Literal
import logging
from collections.abc import Iterable

import agx
import agxSDK
from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.control.signals import Signals
from agxcave.agxenvs.control.joint import Joint, JointGroup
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg

logger = logging.getLogger(__name__)


class ControlInterface:
    def __init__(self, articulation: Articulation) -> None:
        self._sim: agxSDK.Simulation = simulation()
        self._articulation = articulation
        self._cfg: ArticulationCfg = self._articulation.cfg

        self.signals = Signals(articulation.openplx_result, self._cfg.plx_cfg.signal_interface_name)

        self._joints: dict[str, JointGroup] = {}
        self._build_joints()

    @property
    def joints(self) -> Mapping[str, JointGroup]:
        return self._joints

    def send_actuation(self, joint_action: dict[str, float]) -> None:
        for jname, value in joint_action.items():
            joint: JointGroup | None = self.joints.get(jname)
            if joint is None:
                raise KeyError(f"Joint with name {jname} not in Control Interface")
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
        return {jname: self.joints[jname].effort_limit for jname in joint_names}

    def _build_joints(self) -> None:
        plx_cfg = self._cfg.plx_cfg
        scene = self._articulation.openplx_result.scene()

        for joint_name in self._cfg.joint_names:
            plx_joints: tuple[str, ...] = plx_cfg.joint_to_plx_joints[joint_name]

            hinge_joints: list[Joint] = []
            prism_joints: list[Joint] = []

            for jname in plx_joints:
                full_jname = f"{self._cfg.plx_model_name}.{jname}"

                # The plx object can point us to the name of agx constraint
                plx_obj = scene.getObject(f"{jname}.mate")
                if plx_obj is None:
                    raise KeyError(f"No plx object found for {jname!r}.mate")

                constraint_name = plx_obj.getName()
                constraint = self._sim.getConstraint(constraint_name)
                if constraint is None:
                    raise KeyError(f"No constraint found for {full_jname!r}")

                mc, plx_signal_string = self._find_actuator(full_jname)

                hinge = constraint.asHinge()  # type: ignore
                prism = constraint.asPrismatic()  # type: ignore
                joint_constraint = hinge or prism

                if joint_constraint is None:
                    raise ValueError(
                        f"joint {joint_name!r} has neither hinge or prismatic actuators"
                    )

                joint = Joint(
                    actuator=mc,
                    constraint=joint_constraint,
                    sign=plx_cfg.plx_joint_sign.get(jname, 1),
                    signal_alias=plx_signal_string,
                    range=self._find_range(full_jname),
                )

                if hinge is not None:
                    hinge_joints.append(joint)
                elif prism is not None:
                    prism_joints.append(joint)

            self._joints[joint_name] = JointGroup(
                joint_name,
                prismatic_joints=prism_joints,
                hinge_joints=hinge_joints,
            )

    def _find_actuator(self, constraint_name: str) -> tuple[agx.Motor1D | None, str | None]:
        act_name = f"{constraint_name}.actuator"

        # first we check if the motor actually exists in simulation
        c1dof: agx.Constraint1DOF | None = self._sim.getConstraint1DOF(act_name)  # type: ignore
        if c1dof is None:
            logger.info(f"No actuator with name {act_name!r} in simulation")
            return None, None

        # get the actuator motor
        mc: agx.Motor1D = c1dof.getMotor1D()  # type: ignore

        # Try to find a open plx signal string in the signal interface
        signal_alias = self._find_input_signal_for_motor(act_name)

        return mc, signal_alias

    def _find_range(self, plx_constraint_name: str) -> agx.RangeController | None:
        range_name = f"{plx_constraint_name}.range"
        c1dof: agx.Constraint1DOF | None = self._sim.getConstraint1DOF(range_name)  # type: ignore
        if c1dof is None:
            return None

        return c1dof.getRange1D()

    def _find_input_signal_for_motor(self, motor_key: str) -> str | None:
        for sig_string, sig in self.signals.inputs.items():
            sig_name = sig.getName()
            motor_part, suffix = sig_name.rsplit(".", 1)

            if suffix.startswith("enable"):
                continue

            if motor_key == motor_part and motor_part.endswith("actuator"):
                return sig_string

        return None


def build_scene():
    from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
    from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KomatsuExcavatorCfg

    excavator_cfg = KomatsuExcavatorCfg(plx_model_name="PrismaticEffortExcavator")
    excavator = KomatsuExcavator(excavator_cfg)

    ci = ControlInterface(excavator)
    ci.send_actuation(joint_action={"bucket_tilt": 1e6})


if __name__ == "__main__":
    from agxPythonModules.utils.environment import init_app

    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)
