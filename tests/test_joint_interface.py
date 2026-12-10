from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

pytest.importorskip("agx")

from agxcave.agxenvs.assets import LookupTableJointMappingCfg, PolynomialJointMappingCfg
from agxcave.agxenvs.control.joint_interface import JointInterface
import agxcave.agxenvs.control.joint_interface as interface_module

if TYPE_CHECKING:
    from agxcave.agxenvs.assets import Articulation
    from agxcave.agxenvs.assets.joint_mapping import JointMapping
    from agxcave.agxenvs.control.controllers import JointControllerBase
    from agxcave.agxenvs.control.joint import Joint
    from agxcave.agxenvs.control.signals import Signals


def _make_mapping(mapping_type: str, tmp_path: Path) -> JointMapping:
    if mapping_type == "polynomial":
        polynomial_cfg = PolynomialJointMappingCfg(actuator_joint="cylinder", coefficients=(1.0, 2.0))
        return polynomial_cfg.class_type(polynomial_cfg)
    path = tmp_path / "mapping.csv"
    path.write_text("joint_position,actuator_position,derivative\n0,1,2\n2,5,-4\n5,14,-1\n", encoding="utf-8")
    cfg = LookupTableJointMappingCfg(actuator_joint="cylinder", csv_path=path)
    return cfg.class_type(cfg)


def test_joint_interface_close_continues_callchain_and_deletes_refs():
    calls: list[str] = []

    class SignalInterface:
        def close(self):
            calls.append("signals.close")

    interface = JointInterface.__new__(JointInterface)
    interface.signals = cast("Signals", SignalInterface())
    interface._articulation = cast("Articulation", object())

    JointInterface.close(interface)

    assert calls == ["signals.close"]
    with pytest.raises(AttributeError):
        interface._articulation


@pytest.mark.parametrize(
    "mapping_type,expected_position,expected_velocity", [("polynomial", 9.0, 12.0), ("lookup_table", 11.0, -18.0)]
)
def test_joint_interface_maps_position_and_velocity_targets(
    tmp_path: Path, mapping_type: str, expected_position: float, expected_velocity: float
):
    class Controller:
        def __init__(self) -> None:
            self.targets: list[dict[str, float]] = []

        def set_target(self, **target: float) -> None:
            self.targets.append(target)

    interface = JointInterface.__new__(JointInterface)
    interface._joint_mappings = cast(
        "dict[str, JointMapping]",
        {"hinge": _make_mapping(mapping_type, tmp_path)},
    )
    interface._joints = cast("dict[str, Joint]", {"hinge": SimpleNamespace(position=3.0)})
    cylinder_controller = Controller()
    direct_controller = Controller()
    interface._controllers = cast(
        "dict[str, JointControllerBase]",
        {"cylinder": cylinder_controller, "direct": direct_controller},
    )

    interface.set_position_target({"hinge": 4.0, "direct": 5.0})
    interface.set_velocity_target({"hinge": 6.0, "direct": 7.0})

    assert cylinder_controller.targets == [
        {"position": expected_position},
        {"velocity": expected_velocity},
    ]
    assert direct_controller.targets == [
        {"position": 5.0},
        {"velocity": 7.0},
    ]


@pytest.mark.parametrize(
    "setter",
    [JointInterface.set_position_target, JointInterface.set_velocity_target],
)
@pytest.mark.parametrize("mapping_type", ["polynomial", "lookup_table"])
def test_joint_interface_rejects_multiple_commands_for_mapped_actuator(setter, mapping_type: str, tmp_path: Path):
    interface = JointInterface.__new__(JointInterface)
    interface._joint_mappings = cast(
        "dict[str, JointMapping]",
        {"hinge": _make_mapping(mapping_type, tmp_path)},
    )
    interface._joints = cast("dict[str, Joint]", {"hinge": SimpleNamespace(position=0.0)})
    interface._controllers = cast(
        "dict[str, JointControllerBase]",
        {"cylinder": SimpleNamespace(set_target=lambda **_target: None)},
    )

    with pytest.raises(ValueError, match="Multiple commands target actuator 'cylinder'"):
        setter(interface, {"hinge": 1.0, "cylinder": 2.0})


@pytest.mark.parametrize("field", ["position", "velocity", "effort"])
def test_delayed_commands_through_interface_follow_simulation_clock(sim_ctx, field):
    from agxcave.agxenvs.control.controllers import CommandMode, DelayedImplicitJointControllerCfg
    from agxcave.agxenvs.control.controllers.controller_pd import DelayedImplicitJointController
    from test_joint_controllers import make_joint

    controller = DelayedImplicitJointController(
        DelayedImplicitJointControllerCfg(delay=0.2), make_joint("joint"), "input", CommandMode[field.upper()]
    )
    sent = []
    interface = JointInterface.__new__(JointInterface)
    interface._controllers = cast("dict[str, JointControllerBase]", {"joint": controller})
    interface._joint_mappings = {}
    interface.signals = cast("Signals", SimpleNamespace(send=lambda alias, value: sent.append((alias, value))))
    simulation = interface_module.simulation()
    simulation.setTimeStamp(4.0)
    try:
        if field == "position":
            interface.set_position_target({"joint": 0.7})
        elif field == "velocity":
            interface.set_velocity_target({"joint": 0.7})
        else:
            interface.set_effort_target({"joint": 0.7})
        simulation.setTimeStamp(4.199)
        interface.preCollide(4.199)
        simulation.setTimeStamp(4.2)
        interface.preCollide(4.2)
        assert sent == [("input", 0.0), ("input", 0.7)]
    finally:
        simulation.setTimeStamp(0.0)
