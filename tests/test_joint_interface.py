from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

try:
    from agxcave.agxenvs.control.joint_interface import JointInterface
except Exception:
    pytest.skip(
        "AGX Dynamics bindings are required to import JointInterface.",
        allow_module_level=True,
    )

if TYPE_CHECKING:
    from agxcave.agxenvs.assets import Articulation
    from agxcave.agxenvs.assets.joint_mapping import JointMapping
    from agxcave.agxenvs.control.controllers import JointControllerBase
    from agxcave.agxenvs.control.joint import Joint
    from agxcave.agxenvs.control.signals import Signals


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


def test_joint_interface_maps_position_and_velocity_targets():
    from agxcave.agxenvs.assets import PolynomialJointMapping, PolynomialJointMappingCfg

    class Controller:
        def __init__(self) -> None:
            self.targets: list[dict[str, float]] = []

        def set_target(self, **target: float) -> None:
            self.targets.append(target)

    interface = JointInterface.__new__(JointInterface)
    interface._joint_mappings = cast(
        "dict[str, JointMapping]",
        {
            "hinge": PolynomialJointMapping(
                PolynomialJointMappingCfg(
                    actuator_joint="cylinder",
                    coefficients=(1.0, 2.0),
                )
            )
        },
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

    assert cylinder_controller.targets == [{"position": 9.0}, {"velocity": 12.0}]
    assert direct_controller.targets == [{"position": 5.0}, {"velocity": 7.0}]


@pytest.mark.parametrize(
    "setter",
    [JointInterface.set_position_target, JointInterface.set_velocity_target],
)
def test_joint_interface_rejects_multiple_commands_for_mapped_actuator(setter):
    from agxcave.agxenvs.assets import PolynomialJointMapping, PolynomialJointMappingCfg

    interface = JointInterface.__new__(JointInterface)
    interface._joint_mappings = cast(
        "dict[str, JointMapping]",
        {
            "hinge": PolynomialJointMapping(
                PolynomialJointMappingCfg(actuator_joint="cylinder", coefficients=(0.0, 1.0))
            )
        },
    )
    interface._joints = cast("dict[str, Joint]", {"hinge": SimpleNamespace(position=0.0)})
    interface._controllers = cast(
        "dict[str, JointControllerBase]",
        {"cylinder": SimpleNamespace(set_target=lambda **_target: None)},
    )

    with pytest.raises(ValueError, match="Multiple commands target actuator 'cylinder'"):
        setter(interface, {"hinge": 1.0, "cylinder": 2.0})
