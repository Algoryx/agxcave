"""Camera output fake matching the native interface consumed by CameraSensor."""

from types import SimpleNamespace

import numpy as np


class CameraOutput:
    def __init__(self, image: np.ndarray | None):
        self.image = image

    def hasUnreadData(self, _consume: bool) -> bool:
        return self.image is not None

    def view1F32(self):
        return SimpleNamespace(buffer=lambda: self.image)

    def view3U8(self):
        return SimpleNamespace(buffer=lambda: self.image)
