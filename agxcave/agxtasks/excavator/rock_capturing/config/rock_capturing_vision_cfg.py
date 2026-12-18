import math

import agx

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXWithSignalInterfaceCfg
from agxcave.agxenvs.sensors import OpenPLXCameraCfg, SensorAnchorCfg
from agxcave.agxenvs.utils.agx_math import angle_axis_from
from agxcave.agxtasks.excavator import mdp
from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_cfg import (
    SceneCfg,
    ObservationsCfg,
    RockCapturingEnvCfg,
)
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    EXCAVATOR_CAMERA_FILEPATH,
    HINGE_KOMATSU_EXCAVATOR_CFG,
)


def _bucket_camera_anchor() -> SensorAnchorCfg:
    offset = agx.Vec3(0.0, -0.5, 0.3)
    aim_point = agx.Vec3(0.0, -3.0, -1.0)
    forward = aim_point - offset

    yaw = math.atan2(forward.y(), forward.x())
    pitch = math.atan2(-forward.z(), math.hypot(forward.x(), forward.y()))
    rotation = agx.AffineMatrix4x4.rotate(pitch, agx.Vec3.Y_AXIS()) * agx.AffineMatrix4x4.rotate(yaw, agx.Vec3.Z_AXIS())
    angle, axis = angle_axis_from(rotation.getRotate())

    return SensorAnchorCfg(
        source_type="body",
        source_name=HINGE_KOMATSU_EXCAVATOR_CFG.plx_cfg.get_full_name("Bucket"),
        sensor_offset=(offset.x(), offset.y(), offset.z()),
        sensor_rotation=(angle, (axis.x(), axis.y(), axis.z())),
    )


@configclass
class RockCapturingVisionSceneCfg(SceneCfg):
    robot = HINGE_KOMATSU_EXCAVATOR_CFG
    # Update the scene to include the bucket camera
    bucket_camera = OpenPLXCameraCfg(
        anchor=_bucket_camera_anchor(),
        hold_last_frame=True,
        plx_cfg=OpenPLXWithSignalInterfaceCfg(
            namespace="excavator",
            model_path=EXCAVATOR_CAMERA_FILEPATH,
            model_name="ExcavatorCamera",
            signal_interface_name="signal_interface",
        ),
        output_names=("color_output",),
    )


@configclass
class VisionObservationsCfg(ObservationsCfg):
    # Update the observations to include the bucket camera
    @configclass
    class CameraCfg(ObservationGroupCfg):
        """RGB observations from the bucket-mounted camera."""

        rgb = ObservationTermCfg(
            func=mdp.camera_rgb,
            params={"camera_cfg": SceneEntityCfg(name="bucket_camera"), "output_name": "color_output"},
        )

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = False

    camera: CameraCfg = CameraCfg()


@configclass
class RockCapturingVisionEnvCfg(RockCapturingEnvCfg):
    # Override only the scene and observations to add camera
    scene: RockCapturingVisionSceneCfg = RockCapturingVisionSceneCfg()
    observations: ObservationsCfg = VisionObservationsCfg()
