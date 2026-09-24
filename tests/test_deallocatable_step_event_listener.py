from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

try:
    from agxcave.agxenvs.utils.deallocatable_step_event_listener import DeallocateableStepEventListener
except Exception:
    pytest.skip(
        "AGX Dynamics bindings are required to import DeallocateableStepEventListener.",
        allow_module_level=True,
    )


def test_deallocatable_step_event_listener_close_deletes_all_attrs():
    listener = SimpleNamespace(_closed=False, _sim=object(), payload=object())

    DeallocateableStepEventListener.close(cast(DeallocateableStepEventListener, listener))
    DeallocateableStepEventListener.close(cast(DeallocateableStepEventListener, listener))

    assert listener.__dict__ == {}
