# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.sensors import CameraSensorCfg
from agxcave.agxtasks.excavator import mdp
from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_cfg import (
    RockCapturingSceneCfg,
    RockObservationsCfg,
    RockCapturingEnvCfg,
)


@configclass
class RockCapturingVisionSceneCfg(RockCapturingSceneCfg):

    bucket_camera = CameraSensorCfg(
        frame_name="bucket_tip",
        width=640,
        height=480,
        fovy=60.0,
        near=0.1,
        far=100.0,
        depth_camera=False,
    )

@configclass
class VisionObservationsCfg(RockObservationsCfg):

    @configclass
    class CameraCfg(ObservationGroupCfg):
        """Camera observations from the bucket-mounted camera."""

        rgb = ObservationTermCfg(
            func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="bucket_camera")}
        )

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = False

    camera: CameraCfg = CameraCfg()


@configclass
class RockCapturingVisionEnvCfg(RockCapturingEnvCfg):
    # Override only the scene and observations to add camera
    scene: RockCapturingVisionSceneCfg = RockCapturingVisionSceneCfg()
    observations: RockObservationsCfg = VisionObservationsCfg()
