from typing import Mapping
import logging

import agx
import agxSDK
from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.control.signals import Signals
from agxcave.agxenvs.control.joint import Actuator, ActuatedJoint
from agxcave.agxenvs.control.joint import ActuatedJoint2, JointGroup
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg

logger = logging.getLogger(__name__)


class ControlInterface2:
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
            for aj in joint.active_joints:
                self.signals.send(aj.signal_alias, float(aj.sign * value))

    def _build_joints(self) -> None:
        plx_cfg = self._cfg.plx_cfg
        scene = self._articulation.openplx_result.scene()

        for joint_name in self._cfg.joint_names:
            plx_joints: tuple[str, ...] = plx_cfg.joint_to_plx_joints[joint_name]

            hinge_joints: list[ActuatedJoint2] = []
            prism_joints: list[ActuatedJoint2] = []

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

                actuated_joint = ActuatedJoint2(
                    actuator=mc,
                    constraint=joint_constraint,
                    sign=plx_cfg.plx_joint_direction.get(jname, 1),
                    signal_alias=plx_signal_string,
                    range_limit=self._find_range(full_jname),
                )

                if hinge is not None:
                    hinge_joints.append(actuated_joint)
                elif prism is not None:
                    hinge_joints.append(actuated_joint)

            self._joints[joint_name] = JointGroup(
                joint_name,
                prismatic_joints=prism_joints,
                hinge_joints=hinge_joints,
            )

    def _find_actuator(self, constraint_name: str) -> tuple[agx.Motor1D, str | None]:
        act_name = f"{constraint_name}.actuator"

        # first we check if the motor actually exists in simulation
        c1dof: agx.Constraint1DOF | None = self._sim.getConstraint1DOF(act_name)  # type: ignore
        if c1dof is None:
            raise ValueError(f"No actuator with name {act_name!r} in simulation")

        # get the actuator motor
        mc: agx.Motor1D = c1dof.getMotor1D()  # type: ignore

        # Try to find a open plx signal string in the signal interface
        signal_alias = self._find_input_signal_for_motor(act_name)

        return mc, signal_alias

    def _find_range(self, plx_constraint_name: str) -> tuple[float, float]:
        range_name = f"{plx_constraint_name}.range"
        c1dof: agx.Constraint1DOF | None = self._sim.getConstraint1DOF(range_name)  # type: ignore
        if c1dof is None:
            return (-float("inf"), float("inf"))

        rng: agx.RangeReal = c1dof.getRange1D().getRange()
        return (rng.lower(), rng.upper())

    def _find_input_signal_for_motor(self, motor_key: str) -> str | None:
        for sig_string, sig in self.signals.inputs.items():
            sig_name = sig.getName()
            motor_part, suffix = sig_name.rsplit(".", 1)

            if suffix.startswith("enable"):
                continue

            if motor_key == motor_part and motor_part.endswith("actuator"):
                return sig_string

        return None


class ControlInterface:
    def __init__(self, articulation: Articulation) -> None:
        self._sim: agxSDK.Simulation = simulation()
        self._articulation = articulation
        self._cfg: ArticulationCfg = self._articulation.cfg

        self.signals = Signals(articulation.openplx_result, self._cfg.plx_cfg.signal_interface_name)

        self._joints: dict[str, ActuatedJoint] = {}
        self._build_joints()

    @property
    def joints(self) -> Mapping[str, ActuatedJoint]:
        return self._joints

    def send_actuation(self, joint_action: dict[str, float]) -> None:
        for jname, value in joint_action.items():
            joint = self.joints.get(jname)
            if joint is None:
                raise KeyError(f"Joint with name {jname} not in Control Interface")

            for act in joint.active_actuators:
                self.signals.send(act.plx_signal_name, float(act.direction * value))  # type: ignore

    def _build_joints(self) -> None:
        plx_cfg = self._cfg.plx_cfg

        for joint_name in self._cfg.joint_names:
            constraint_names = plx_cfg.joint_to_agx_constraint_mapping[joint_name]

            hinge_actuators: list[Actuator] = []
            prism_actuators: list[Actuator] = []

            for cname in constraint_names:
                full_cname = f"{self._cfg.plx_model_name}.{cname}"
                constraint = self._sim.getConstraint(full_cname)
                if constraint is None:
                    raise KeyError(f"No constraint found for {full_cname!r}")

                mc, plx_signal_string = self._find_motor(cname)

                hinge = constraint.asHinge()  # type: ignore
                prism = constraint.asPrismatic()  # type: ignore
                joint_constraint = hinge or prism

                if joint_constraint is None:
                    raise ValueError(
                        f"joint {joint_name!r} has neither hinge or prismatic actuators"
                    )

                actuator = Actuator(
                    motor=mc,
                    constraint=joint_constraint,
                    direction=plx_cfg.agx_constraint_direction.get(cname, 1),
                    plx_signal_name=plx_signal_string,
                    range_limit=self._find_range(cname),
                )

                if hinge is not None:
                    hinge_actuators.append(actuator)
                elif prism is not None:
                    prism_actuators.append(actuator)

            self._joints[joint_name] = ActuatedJoint(
                joint_name,
                prismatic_actuators=prism_actuators,
                hinge_actuators=hinge_actuators,
            )

    def _find_motor(self, constraint_name: str) -> tuple[agx.Motor1D, str | None]:
        model_name = self._cfg.plx_model_name
        plx_cfg = self._cfg.plx_cfg

        motor_constraint_name = plx_cfg.agx_to_plx_constraint_mapping[constraint_name]
        base = f"{model_name}.{motor_constraint_name}"

        selected_c1dof: agx.Constraint1DOF | None = None
        selected_signal_string: str | None = None

        for suffix in ("motor", "force_motor", "torque_motor"):
            motor_name = f"{base}.{suffix}"

            # first we check if the motor actually exists in simulation
            c1dof: agx.Constraint1DOF | None = self._sim.getConstraint1DOF(motor_name)  # type: ignore
            if c1dof is None:
                continue

            # Try to find a open plx signal string in the signal interface
            signal_string = self._find_input_signal_for_motor(motor_name)

            # Best case: motor exists in simulation and in the signal interface
            if signal_string is not None:
                selected_c1dof = c1dof
                selected_signal_string = signal_string
                break

            # No signal but motor exists
            selected_c1dof = c1dof

        if selected_c1dof is None:
            raise ValueError(f"Constraint {constraint_name} has no corresponding motor")

        mc: agx.Motor1D = selected_c1dof.getMotor1D()  # type: ignore
        return mc, selected_signal_string

    def _find_range(self, constraint_name: str) -> tuple[float, float]:
        model_name = self._cfg.plx_model_name
        plx_name = self._cfg.plx_cfg.agx_to_plx_constraint_mapping[constraint_name]
        plx_base_name = f"{model_name}.{plx_name}.range"

        c1dof: agx.Constraint1DOF | None = self._sim.getConstraint1DOF(plx_base_name)  # type: ignore
        if c1dof is None:
            return (-float("inf"), float("inf"))

        rng: agx.RangeReal = c1dof.getRange1D().getRange()
        return (rng.lower(), rng.upper())

    def _find_input_signal_for_motor(self, motor_key: str) -> str | None:
        for sig_string, sig in self.signals.inputs.items():
            sig_name = sig.getName()
            motor_part, suffix = sig_name.rsplit(".", 1)

            if suffix.startswith("enable"):
                continue

            if motor_key == motor_part and motor_part.endswith("motor"):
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
