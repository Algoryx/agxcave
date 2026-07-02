from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg

# Add CurriculumTermCfg to your existing managers import
from agxcave.agxenvs.managers import (
    RewardTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    ObservationGroupCfg,
    TerminationTermCfg,
    CurriculumTermCfg,
)

# Add the new command configuration
from agxcave.agxenvs.mdp import UniformPositionCommandCfg

from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
    FrictionModelCfg,
    AssetMaterialRef,
)
from agxcave.agxenvs.sensors import CameraSensorCfg
from agxcave.agxenvs.assets.Franka.franka_cfg import FRANKA_PANDA_CFG
from agxcave.agxtasks.Franka import mdp

from agxcave.agxenvs.mdp.actions.actions_cfg import (
    JointPositionActionCfg,
    BinaryJointPositionActionCfg,
)
from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg

from agxcave.agxtasks.Franka.lift.config.lift_cfg import (
    FrankaCubeLiftEnvCfg,
    ObservationsCfg,
    SceneCfg,
    TerminationsCfg,
)


@configclass
class VisionSceneCfg(SceneCfg):
    third_person_view = CameraSensorCfg(
        origin_type="body",
        origin_name=f"{FRANKA_PANDA_CFG.model_name}.{FRANKA_PANDA_CFG.reference_body_name}",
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
        origin_name=f"{FRANKA_PANDA_CFG.model_name}.{FRANKA_PANDA_CFG.ee_frame_name}",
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
class VisionTerminationsCfg(TerminationsCfg):
    object_dropping = TerminationTermCfg(
        func=mdp.object_lifted,
        time_out=False,
        params={"maximum_height": 0.3, "object_cfg": SceneEntityCfg("cube")},
    )


@configclass
class FrankaCubeLiftVisionEnvCfg(FrankaCubeLiftEnvCfg):
    # Override only the scene and observations to add camera
    scene: VisionSceneCfg = VisionSceneCfg()
    observations: VisionObservationsCfg = VisionObservationsCfg()
    terminations: VisionTerminationsCfg = VisionTerminationsCfg()
