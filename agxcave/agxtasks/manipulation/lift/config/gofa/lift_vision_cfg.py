from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.sensors import CameraSensorCfg

from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs import mdp

from agxcave.agxenvs.assets.GoFa.gofa_cfg import GOFA_WIDE_GRIPPER_CFG
from agxcave.agxtasks.GoFa.lift.config.lift_cfg import SceneCfg, ObservationsCfg, GoFaCubeLiftEnvCfg


@configclass
class LiftVisionSceneCfg(SceneCfg):
    scene_decorator = SceneDecoratorCfg(enable_shadows=False, shadow_method=1)

    third_person_view = CameraSensorCfg(
        origin_type="body",
        origin_name=f"{GOFA_WIDE_GRIPPER_CFG.model_name}.{GOFA_WIDE_GRIPPER_CFG.reference_body_name}",
        show_in_viewer=True,
        width=640,
        height=480,
        fovy=60.0,
        near=0.1,
        far=100.0,
        depth_camera=False,
        eye_relative=(0.0629, -0.1673, 1.2),
        center_relative=(0.4013, -0.0227, 0.5440),
        up=(0.9071, 0.2053, 0.3674),
    )

    first_person_view = CameraSensorCfg(
        origin_type="observer",
        origin_name=f"{GOFA_WIDE_GRIPPER_CFG.model_name}.{GOFA_WIDE_GRIPPER_CFG.ee_frame_name}",
        show_in_viewer=False,
        width=640,
        height=480,
        fovy=60.0,
        near=0.1,
        far=100.0,
        depth_camera=False,
        eye_relative=(0.0, 0.0, -0.11),
        center_relative=(0.0, 0, 0.0),
        up=(0.0, 0.1, 0.0),
    )


@configclass
class VisionObservationsCfg:
    @configclass
    class CameraCfg(ObservationGroupCfg):
        """Camera observations from both ee-mounted and stationary cameras."""

        third_person_view = ObservationTermCfg(
            func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="third_person_view")}
        )
        first_person_view = ObservationTermCfg(
            func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="first_person_view")}
        )

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = False

    images: CameraCfg = CameraCfg()
    state: ObservationsCfg.PolicyCfg = ObservationsCfg.PolicyCfg()


@configclass
class LiftPositionVisionEnvCfg(GoFaCubeLiftEnvCfg):
    # Override only the scene and observations to add camera
    scene: LiftVisionSceneCfg = LiftVisionSceneCfg()
    observations: VisionObservationsCfg = VisionObservationsCfg()
