from typing import Literal, Sequence, override

from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXWithSignalInterfaceCfg
from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .camera import AssetCamera, Camera, OpenPLXCamera
from .sensor_anchor_cfg import SensorAnchorCfg
from .sensor_cfg import SensorCfg

type CameraAssetName = Literal["basic", "SICK PLB-521", "SICK PLB-522"]
"""Asset names are based on the corresponding .openplx filenames."""


@configclass
class CameraCfg(SensorCfg):
    """Base config for a camera."""

    class_type: type[Camera] = Camera

    anchor: SensorAnchorCfg = SensorAnchorCfg()
    """Specifies how to anchor the camera to the scene.

    The camera is rigidly attached to the anchor's rigid body, or to the
    world if the anchor has no rigid body. The mounting pose is determined
    at initialization.

    Moving or rotating an observer frame independently after initialization
    does not reposition the camera. For a movable mount, attach the camera
    to a separate rigid body and control its motion through joints.
    """

    hold_last_frame: bool = False
    """Reuse the last frame for each output between captures.

    Useful when the sampling frequency exceeds the camera's capture rate,
    as intermediate samples would otherwise return ``None``.

    Reset clears held frames and discards unread frames from before reset.
    """


@configclass
class OpenPLXCameraCfg(CameraCfg):
    """Configuration for importing a camera from an OpenPLX model.

    For rendered reset observations, expose a camera-wide ``CameraCaptureInput``
    named ``capture`` with a one-byte boolean value as in ``Assets/Base.openplx``.
    """

    class_type: type[OpenPLXCamera] = OpenPLXCamera

    plx_cfg: OpenPLXWithSignalInterfaceCfg = MISSING

    output_names: Sequence[str] = MISSING
    """List of names of camera output signals."""

    @override
    def validate(self) -> None:
        super().validate()
        if not self.output_names or len(set(self.output_names)) != len(self.output_names):
            raise ValueError("output_names must contain one or more distinct signal names")


@configclass
class AssetCameraCfg(CameraCfg):
    """Select a bundled camera by name and use its predefined outputs."""

    class_type: type[AssetCamera] = AssetCamera

    asset_name: CameraAssetName = "basic"
    """Name of the camera asset to load."""
