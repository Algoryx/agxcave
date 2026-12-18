from __future__ import annotations

import pytest

from agxcave.agxenvs.utils.cleanup import CleanupStack

try:
    from agxcave.agxenvs.utils.deallocatable_step_event_listener import DeallocateableStepEventListener
except Exception:
    pytest.skip(
        "AGX Dynamics bindings are required to import DeallocateableStepEventListener.",
        allow_module_level=True,
    )


@pytest.mark.parametrize("register", [False, True], ids=["unregistered", "registered"])
def test_deallocatable_step_event_listener_close_deletes_all_attrs(sim_ctx, register):
    class Listener(DeallocateableStepEventListener):
        def __init__(self) -> None:
            super().__init__()
            self.payload = object()

    with CleanupStack() as cleanup:
        listener = Listener()
        cleanup.callback(listener.close)
        listener_id = listener.getUuid()
        if register:
            assert sim_ctx.sim.add(listener)

        listener.close()
        listener.close()

        assert listener.__dict__ == {}
        assert sim_ctx.sim.getEventListener(listener_id) is None
