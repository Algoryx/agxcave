"""Camera output fake matching the native interface consumed by CameraSensor."""

from types import SimpleNamespace

import numpy as np


class CameraOutput:
    def __init__(self, image: np.ndarray | None):
        self.image = image

    def hasUnreadData(self, _consume: bool) -> bool:
        return self.image is not None

    def capture(self) -> None:
        """Request a frame; tests supply its pixels from their render callback."""

    def setManualCapture(self) -> None:
        """Use explicit capture requests during reset."""

    def setConstantCapture(self, framerate: float) -> None:
        """Resume the configured stream after reset."""

    def view1F32(self):
        return SimpleNamespace(buffer=lambda: self.image)

    def view3U8(self):
        return SimpleNamespace(buffer=lambda: self.image)
