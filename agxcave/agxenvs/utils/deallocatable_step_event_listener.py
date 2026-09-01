from __future__ import annotations

import agxSDK


class DeallocateableStepEventListener(agxSDK.StepEventListener):
    """Step listener that work around the SWIG never deallocated bug by removing all attributes on close."""

    def __init__(self, mask: int = agxSDK.StepEventListener.PRE_STEP | agxSDK.StepEventListener.POST_STEP) -> None:
        super().__init__(mask)

    def close(self) -> None:
        for name in tuple(self.__dict__):
            if name != "_closed":
                delattr(self, name)
