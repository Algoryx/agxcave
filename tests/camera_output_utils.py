"""Test camera configuration and fake OpenPLX control reads."""

from pathlib import Path

import numpy as np

from agxcave.agxenvs.assets import ASSETS_DIR
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXWithSignalInterfaceCfg
from agxcave.agxenvs.sensors import OpenPLXCameraCfg

# TODO: Before merging, should this entire file be removed?
TEST_CAMERA_CFG = OpenPLXCameraCfg(
    plx_cfg=OpenPLXWithSignalInterfaceCfg(
        namespace=None,
        model_name="TestCamera",
        model_path=Path(__file__).parent / "data/openplx/test_camera.openplx",
        signal_interface_name="signal_interface",
        additional_bundle_paths=(ASSETS_DIR / "cameras",),
    ),
    output_names=("color_output",),
)


class CameraOutput:
    def __init__(self, name: str, image: np.ndarray | None):
        self.name = name
        self.image = image

    def read_as_memoryview(self, output_name: str) -> memoryview:
        assert output_name == self.name
        return memoryview(self.image if self.image is not None else b"")

    def consume(self, output_name: str) -> memoryview:
        buffer = self.read_as_memoryview(output_name)
        self.image = None
        return buffer
