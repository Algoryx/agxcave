# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.sensors import CameraSensorCfg

from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    KOMATSU_EXCAVATOR_CFG,
    base_observer_name,
)
from agxcave.agxenvs import mdp
from agxcave.agxtasks.excavator.trenching.config.trenching_cfg import (
    SceneCfg,
    ObservationsCfg,
    TrenchingEnvCfg,
)


@configclass
class TrenchingVisionSceneCfg(SceneCfg):
    scene_decorator = SceneDecoratorCfg(enable_shaders=False, enable_shadows=False, shadow_method=1)
    robot = KOMATSU_EXCAVATOR_CFG
    # extend with camera
    cabin_camera = CameraSensorCfg(
        origin_type="observer",
        origin_name=base_observer_name(KOMATSU_EXCAVATOR_CFG),
        show_in_viewer=True,
        width=640,
        height=480,
        fovy=60.0,
        near=0.1,
        far=100.0,
        depth_camera=False,
        eye_relative=(0.0, 0.7, 1.0),
        center_relative=(3.0, 0.5, 0.0),
        up=(0.0, 0.0, 1.0),
    )


@configclass
class VisionObservationsCfg(ConfigBase):
    @configclass
    class CameraCfg(ObservationGroupCfg):
        """Camera observations from both bucket-mounted and stationary cameras."""

        rgb = ObservationTermCfg(func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="cabin_camera")})

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = False

    images: CameraCfg = CameraCfg()
    state: ObservationsCfg.PolicyCfg = ObservationsCfg.PolicyCfg()


@configclass
class TrenchingVisionEnvCfg(TrenchingEnvCfg):
    # Override only the scene and observations to add camera
    scene: TrenchingVisionSceneCfg = TrenchingVisionSceneCfg()
    observations: VisionObservationsCfg = VisionObservationsCfg()
