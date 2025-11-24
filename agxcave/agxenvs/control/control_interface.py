from typing import Mapping
import logging

import agx
from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.control.signals import Signals
from agxcave.agxenvs.control.joint import Actuator, ActuatedJoint
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg

logger = logging.getLogger(__name__)


class ControlInterface:
    def __init__(self, articulation: Articulation) -> None:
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

            active_actuators = joint.active_actuators
            for act in active_actuators:
                d = act.direction
                self.signals.send(act.plx_signal_name, float(d * value))

    def _build_joints(self) -> None:
        cfg = self._cfg
        plx_cfg = cfg.plx_cfg

        sim = simulation()
        model_name = cfg.plx_model_name

        for joint_name in self._cfg.joint_names:
            constraint_names = plx_cfg.joint_to_agx_constraint_mapping[joint_name]

            hinge_actuators: list[Actuator] = []
            prism_actuators: list[Actuator] = []

            for cname in constraint_names:
                full_cname = f"{model_name}.{cname}"
                constraint = sim.getConstraint(full_cname)
                if constraint is None:
                    raise KeyError(f"No constraint found for {full_cname!r}")

                direction = plx_cfg.agx_constraint_direction.get(cname, 1)

                mc, plx_signal_string = self._find_motor(cname)

                rng = self._find_range(cname)

                hinge = constraint.asHinge()  # type: ignore
                prism = constraint.asPrismatic()  # type: ignore

                if hinge is not None:
                    actuator = Actuator(
                        motor=mc,
                        constraint=hinge,
                        direction=direction,
                        plx_signal_name=plx_signal_string,
                        range_limit=rng,
                    )
                    hinge_actuators.append(actuator)
                elif prism is not None:
                    actuator = Actuator(
                        motor=mc,
                        constraint=prism,
                        direction=direction,
                        plx_signal_name=plx_signal_string,
                        range_limit=rng,
                    )
                    prism_actuators.append(actuator)
                else:
                    raise ValueError(f"joint {joint_name} has neither hinge or prismatic actuators")

            self._joints[joint_name] = ActuatedJoint(
                joint_name,
                prismatic_actuators=prism_actuators,
                hinge_actuators=hinge_actuators,
            )

    def _find_motor(self, constraint_name: str) -> tuple[agx.Motor1D, str | None]:
        sim = simulation()
        model_name = self._cfg.plx_model_name

        motor_constraint_name = self._cfg.plx_cfg.agx_to_plx_constraint_mapping[constraint_name]
        base = f"{model_name}.{motor_constraint_name}"

        selected_c1dof: agx.Constraint1DOF | None = None
        selected_signal_string: str | None = None

        for suffix in ("motor", "force_motor", "torque_motor"):
            motor_name = f"{base}.{suffix}"

            # first we check if the motor actually exists in simulation
            c1dof: agx.Constraint1DOF | None = sim.getConstraint1DOF(motor_name)  # type: ignore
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
        sim = simulation()
        model_name = self._cfg.plx_model_name
        plx_name = self._cfg.plx_cfg.agx_to_plx_constraint_mapping[constraint_name]
        plx_base_name = f"{model_name}.{plx_name}.range"

        c1dof: agx.Constraint1DOF | None = sim.getConstraint1DOF(plx_base_name)  # type: ignore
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
