from __future__ import annotations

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
