"""Probe OpenPLX's newer control interface against existing agxcave models.

This is intentionally a diagnostic script, not framework code. It loads the
OpenPLX models directly, bypassing agxcave's ``JointInterface`` so the legacy
signal queue path cannot overwrite the control-interface input.

Run from the agxcave repo root after sourcing AGX and activating the venv:

    python scripts/debug/openplx_control_interface_probe.py
    python scripts/debug/openplx_control_interface_probe.py --asset all-assets --no-signal-queues
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Iterable

import agxOpenPLX
from agxPythonModules.openplx.control import PyControlInterface
from agxPythonModules.utils.environment import application, root

from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG, make_franka_cfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    HINGE_KOMATSU_EXCAVATOR_CFG,
    KOMATSU_EXCAVATOR_CFG,
)
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg


@dataclass(frozen=True)
class ProbeModel:
    label: str
    cfg: Any


def _try_control_write(control: PyControlInterface, input_name: str, value: float) -> str:
    """Try both likely JSON shapes for a single-field scalar control."""
    attempts = [
        ("collapsed", value),
        ("object:angle", {"angle": value}),
        ("object:value", {"value": value}),
    ]
    errors: list[str] = []
    for label, payload in attempts:
        try:
            ok = control.write(input_name, payload)
            if not ok:
                errors.append(f"{label}: write returned False")
                continue
            control.heap_if.flush()
            return label
        except Exception as exc:  # noqa: BLE001 - diagnostic script should report all variants.
            errors.append(f"{label}: {type(exc).__name__}: {exc}")

    joined = "\n  ".join(errors)
    raise RuntimeError(f"All control write attempts failed for {input_name!r}:\n  {joined}")


def _load_cfg(cfg, use_signal_queues: bool):
    opt_params = agxOpenPLX.OptParams().withModelName(cfg.model_name)
    if use_signal_queues:
        opt_params = opt_params.withSignalQueues()
    load_result = application().loadOpenPlxFile(str(cfg.plx_cfg.model_path), root(), opt_params)
    interface = load_result.scene().getObject(cfg.plx_cfg.signal_interface_name)
    if interface is None:
        raise RuntimeError(f"Could not find interface {cfg.plx_cfg.signal_interface_name!r}.")
    return load_result, interface


def _load_franka(use_signal_queues: bool):
    cfg = FRANKA_PANDA_CFG.copy()
    load_result, interface = _load_cfg(cfg, use_signal_queues)
    assembly = load_result.assembly().get()
    constraints = {
        "panda_joint1_input": assembly.getConstraint(f"{cfg.model_name}.panda_joint1_actuator"),
        "panda_joint2_input": assembly.getConstraint(f"{cfg.model_name}.panda_joint2_actuator"),
        "panda_joint3_input": assembly.getConstraint(f"{cfg.model_name}.panda_joint3_actuator"),
        "panda_finger_joint1_input": assembly.getConstraint(f"{cfg.model_name}.panda_finger_joint1_actuator"),
    }
    missing = [name for name, constraint in constraints.items() if constraint is None]
    if missing:
        raise RuntimeError(f"Could not find AGX constraints for {missing}.")
    return cfg, load_result, interface, constraints


def _constraint_target_position(constraint) -> float | None:
    """Best-effort getter for the position target on a torsion spring/lock controller."""
    try:
        constraint_1d = constraint.asConstraint1DOF()
        if constraint_1d is not None:
            lock = constraint_1d.getLock1D()
            if lock is not None:
                return float(lock.getPosition())
    except Exception:  # noqa: BLE001 - diagnostic best effort.
        pass

    for method_name in ("getLock1D", "getAngle", "getPosition"):
        method = getattr(constraint, method_name, None)
        if not callable(method):
            continue
        try:
            obj = method()
        except Exception:  # noqa: BLE001 - diagnostic best effort.
            continue
        if hasattr(obj, "getPosition"):
            return float(obj.getPosition())
        if isinstance(obj, (float, int)):
            return float(obj)
    return None


def run_probe(target: float, use_signal_queues: bool, collapse_single_field_controls: bool) -> None:
    sim_ctx = SimulationContext(
        SimulationCfg(headless=True, render_interval=0),
        agx_args=None,
    )

    try:
        cfg, load_result, interface, constraints = _load_franka(use_signal_queues)
        control = PyControlInterface(
            load_result,
            interface,
            collapse_single_field_controls=collapse_single_field_controls,
        )

        targets = {
            "panda_joint1_input": target,
            "panda_joint2_input": -0.15,
            "panda_joint3_input": 0.10,
            "panda_finger_joint1_input": 0.025,
        }
        initial_targets = {
            name: _constraint_target_position(constraint)
            for name, constraint in constraints.items()
        }
        print("OpenPLX control probe")
        print(f"  model: {cfg.model_name}")
        print(f"  loaded with signal queues: {use_signal_queues}")
        print(f"  collapse single-field controls: {collapse_single_field_controls}")
        print(f"  interface: {cfg.plx_cfg.signal_interface_name}")
        print(f"  inputs: {sorted(interface.getInputs().keys())}")
        print(f"  outputs: {sorted(interface.getOutputs().keys())}")
        print(f"  initial constraint targets/positions: {initial_targets}")

        write_modes = {}
        for input_name, value in targets.items():
            write_modes[input_name] = _try_control_write(control, input_name, value)
        sim_ctx.step(render=False)

        final_targets = {
            name: _constraint_target_position(constraint)
            for name, constraint in constraints.items()
        }
        print(f"  write modes that worked: {write_modes}")
        print(f"  targets sent with PyControlInterface: {targets}")
        print(f"  constraint targets/positions after one step: {final_targets}")

        failures = {
            name: (expected, final_targets[name])
            for name, expected in targets.items()
            if final_targets[name] is None or abs(final_targets[name] - expected) > 1.0e-9
        }
        if not failures:
            print("  result: PASS")
        else:
            print("  result: INCONCLUSIVE")
            print(f"  failed target checks: {failures}")
            print("  note: writes succeeded, but not all inspected AGX constraint targets showed the target.")
    finally:
        sim_ctx.close()


def _load_excavator(use_signal_queues: bool):
    cfg = KOMATSU_EXCAVATOR_CFG.copy()
    load_result, interface = _load_cfg(cfg, use_signal_queues)
    return cfg, load_result, interface


def run_excavator_output_probe(use_signal_queues: bool, collapse_single_field_controls: bool) -> None:
    """Read a few excavator outputs through PyControlInterface."""
    sim_ctx = SimulationContext(
        SimulationCfg(headless=True, render_interval=0),
        agx_args=None,
    )

    output_names = (
        "pos_bucket_cyl",
        "vel_bucket_cyl",
        "pos_arm_cyl",
        "vel_arm_cyl",
    )

    try:
        cfg, load_result, interface = _load_excavator(use_signal_queues)
        control = PyControlInterface(
            load_result,
            interface,
            collapse_single_field_controls=collapse_single_field_controls,
        )

        print("OpenPLX control output probe")
        print(f"  model: {cfg.model_name}")
        print(f"  loaded with signal queues: {use_signal_queues}")
        print(f"  collapse single-field controls: {collapse_single_field_controls}")
        print(f"  interface: {cfg.plx_cfg.signal_interface_name}")
        print(f"  inputs: {sorted(interface.getInputs().keys())}")
        print(f"  outputs: {sorted(interface.getOutputs().keys())}")

        for step_index in range(3):
            sim_ctx.step(render=False)
            values = {}
            errors = {}
            for output_name in output_names:
                try:
                    values[output_name] = control.read(output_name)
                except Exception as exc:  # noqa: BLE001 - diagnostic script should report all outputs.
                    errors[output_name] = f"{type(exc).__name__}: {exc}"
            print(f"  step {step_index + 1} output values: {values}")
            if errors:
                print(f"  step {step_index + 1} output read errors: {errors}")

        print("  result: PASS if values above are populated without read errors.")
    finally:
        sim_ctx.close()


def _probe_models() -> tuple[ProbeModel, ...]:
    prismatic_effort_excavator = KOMATSU_EXCAVATOR_CFG.copy()
    prismatic_effort_excavator.model_name = "PrismaticEffortExcavator"

    return (
        ProbeModel("franka-position", make_franka_cfg("PlxPandaWithToolPositionControl")),
        ProbeModel("franka-torque", make_franka_cfg("PlxPandaWithToolTorqueControl")),
        ProbeModel("excavator-prismatic-velocity", KOMATSU_EXCAVATOR_CFG.copy()),
        ProbeModel("excavator-hinge-velocity", HINGE_KOMATSU_EXCAVATOR_CFG.copy()),
        ProbeModel("excavator-prismatic-effort", prismatic_effort_excavator),
        ProbeModel("forwarder-prismatic-velocity", KOMATSU_FORWARDER_CFG.copy()),
    )


def _write_payload_candidates(input_name: str) -> tuple[tuple[str, Any], ...]:
    """Return conservative payloads for the input shapes used by agxcave assets."""
    if "torque_range" in input_name:
        return (
            ("object:min-max", {"min": -10.0, "max": 10.0}),
            ("object:lower-upper", {"lower": -10.0, "upper": 10.0}),
            ("object:x-y", {"x": -10.0, "y": 10.0}),
            ("list:2", [-10.0, 10.0]),
        )
    if "gear" in input_name:
        return (
            ("int", 1),
            ("object:value", {"value": 1}),
        )
    if "force" in input_name or "effort" in input_name:
        return (
            ("float", 0.01),
            ("object:force", {"force": 0.01}),
            ("object:torque", {"torque": 0.01}),
            ("object:value", {"value": 0.01}),
        )
    if "torque" in input_name:
        return (
            ("float", 0.01),
            ("object:torque", {"torque": 0.01}),
            ("object:value", {"value": 0.01}),
        )
    if "finger" in input_name and "force" not in input_name:
        return (
            ("float", 0.025),
            ("object:position", {"position": 0.025}),
            ("object:value", {"value": 0.025}),
        )
    return (
        ("float", 0.01),
        ("object:value", {"value": 0.01}),
        ("object:angle", {"angle": 0.01}),
        ("object:angular_velocity", {"angular_velocity": 0.01}),
        ("object:velocity", {"velocity": 0.01}),
        ("object:force", {"force": 0.01}),
        ("object:torque", {"torque": 0.01}),
    )


def _try_payloads(control: PyControlInterface, signal_name: str, payloads: Iterable[tuple[str, Any]]) -> tuple[bool, str]:
    errors = []
    for label, payload in payloads:
        try:
            ok = control.write(signal_name, payload)
            if not ok:
                errors.append(f"{label}: write returned False")
                continue
            control.heap_if.flush()
            return True, label
        except Exception as exc:  # noqa: BLE001 - diagnostic script should report all variants.
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
    return False, "; ".join(errors)


def run_all_io_probe(use_signal_queues: bool, collapse_single_field_controls: bool) -> None:
    """Try every input and output exposed by known agxcave OpenPLX assets."""
    print("OpenPLX control interface input/output matrix")
    print(f"  loaded with signal queues: {use_signal_queues}")
    print(f"  collapse single-field controls: {collapse_single_field_controls}")

    for model in _probe_models():
        sim_ctx = SimulationContext(
            SimulationCfg(headless=True, render_interval=0),
            agx_args=None,
        )
        try:
            cfg = model.cfg.copy()
            load_result, interface = _load_cfg(cfg, use_signal_queues)
            control = PyControlInterface(
                load_result,
                interface,
                collapse_single_field_controls=collapse_single_field_controls,
            )

            inputs = sorted(interface.getInputs().keys())
            outputs = sorted(interface.getOutputs().keys())
            print()
            print(f"[{model.label}]")
            print(f"  model: {cfg.model_name}")
            print(f"  inputs ({len(inputs)}): {inputs}")
            print(f"  outputs ({len(outputs)}): {outputs}")

            for input_name in inputs:
                ok, detail = _try_payloads(control, input_name, _write_payload_candidates(input_name))
                result = "PASS" if ok else "FAIL"
                print(f"  input  {result:4} {input_name}: {detail}")

            sim_ctx.step(render=False)
            for output_name in outputs:
                try:
                    value = control.read(output_name)
                    print(f"  output PASS {output_name}: {value!r}")
                except Exception as exc:  # noqa: BLE001 - diagnostic script should report all outputs.
                    print(f"  output FAIL {output_name}: {type(exc).__name__}: {exc}")
        finally:
            sim_ctx.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--asset",
        choices=("franka-inputs", "excavator-outputs", "all-assets"),
        default="franka-inputs",
        help="Which diagnostic to run.",
    )
    parser.add_argument("--target", type=float, default=0.25)
    parser.add_argument("--no-signal-queues", action="store_true")
    parser.add_argument(
        "--expanded-controls",
        action="store_true",
        help=(
            "Disable collapse_single_field_controls. Useful for testing the "
            "object payload shape, e.g. {'position': value} for Position1DInput."
        ),
    )
    args = parser.parse_args()
    use_signal_queues = not args.no_signal_queues
    collapse_single_field_controls = not args.expanded_controls
    if args.asset == "franka-inputs":
        run_probe(
            args.target,
            use_signal_queues=use_signal_queues,
            collapse_single_field_controls=collapse_single_field_controls,
        )
    elif args.asset == "excavator-outputs":
        run_excavator_output_probe(
            use_signal_queues=use_signal_queues,
            collapse_single_field_controls=collapse_single_field_controls,
        )
    else:
        run_all_io_probe(
            use_signal_queues=use_signal_queues,
            collapse_single_field_controls=collapse_single_field_controls,
        )


if __name__ == "__main__":
    main()
