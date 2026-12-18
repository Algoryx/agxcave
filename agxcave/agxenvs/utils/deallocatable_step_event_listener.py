from __future__ import annotations

import agxSDK


class DeallocateableStepEventListener(agxSDK.StepEventListener):
    """Step listener that work around the SWIG never deallocated bug by removing all attributes on close."""

    def __init__(self, mask: int = agxSDK.StepEventListener.PRE_STEP | agxSDK.StepEventListener.POST_STEP) -> None:
        super().__init__(mask)

    def close(self) -> None:
        # The simulation can outlive the scene, so each listener unregisters itself
        # on close to prevent AGX from calling it after its Python state is cleared.
        if "this" in self.__dict__:
            sim = self.getSimulation()
            if sim is not None and not sim.remove(self):
                raise RuntimeError(f"Failed to unregister {type(self).__name__} from its simulation.")

        for name in tuple(self.__dict__):
            delattr(self, name)
