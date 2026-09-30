# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.sensors import CameraSensorCfg
from agxcave.agxtasks.excavator import mdp
from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_cfg import (
    SceneCfg,
    ObservationsCfg,
    RockCapturingEnvCfg,
)
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    HINGE_KOMATSU_EXCAVATOR_CFG,
)


@configclass
class RockCapturingVisionSceneCfg(SceneCfg):
    robot = HINGE_KOMATSU_EXCAVATOR_CFG
    # Update the scene to include the bucket camera
    bucket_camera = CameraSensorCfg(
        origin_type="body",
        origin_name=HINGE_KOMATSU_EXCAVATOR_CFG.plx_cfg.get_full_name("Bucket"),
        show_in_viewer=True,
        width=640,
        height=480,
        fovy=60.0,
        near=0.1,
        far=100.0,
        depth_camera=False,
        eye_relative=(0.0, -0.5, 0.3),
        center_relative=(0.0, -3.0, -1.0),
        up=(0.0, 0.0, 1.0),
    )


@configclass
class VisionObservationsCfg(ObservationsCfg):
    # Update the observations to include the bucket camera
    @configclass
    class CameraCfg(ObservationGroupCfg):
        """Camera observations from both bucket-mounted and stationary cameras."""

        rgb = ObservationTermCfg(func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="bucket_camera")})

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = False

    camera: CameraCfg = CameraCfg()


@configclass
class RockCapturingVisionEnvCfg(RockCapturingEnvCfg):
    # Override only the scene and observations to add camera
    scene: RockCapturingVisionSceneCfg = RockCapturingVisionSceneCfg()
    observations: ObservationsCfg = VisionObservationsCfg()
