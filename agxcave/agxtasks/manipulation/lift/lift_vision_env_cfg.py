from agxcave.agxenvs.managers import (
    ObservationGroupCfg,
    ObservationTermCfg,
    TerminationTermCfg,
)
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    ContactMaterialParametersCfg,
)
from agxcave.agxenvs.sensors import CameraSensorCfg
from agxcave.agxenvs.utils.configclass import MISSING, configclass
from agxcave.agxtasks.manipulation.lift import mdp

from .lift_env_cfg import LiftEnvCfg, LiftTerminationsCfg, ObjectTableSceneCfg

GRIPPER_CM_PARAMS = ContactMaterialParametersCfg(
    restitution=0.0,
    friction_coefficient=0.6,
)


@configclass
class ObjectTableVisionSceneCfg(ObjectTableSceneCfg):
    over_the_shoulder_view = CameraSensorCfg(
        origin_type="body",
        origin_name=MISSING,
        show_in_viewer=False,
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
        origin_name=MISSING,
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

    side_view = CameraSensorCfg(
        origin_type="body",
        origin_name=MISSING,
        show_in_viewer=True,
        width=640,
        height=480,
        fovy=60.0,
        near=0.1,
        far=100.0,
        depth_camera=False,
        eye_relative=(0.2334, -1.8383, 0.9429),
        center_relative=(0.1674, -0.0624, 0.6423),
        up=(0.0000, 0.1414, 0.9899),
    )


@configclass
class VisionObservationsCfg:
    @configclass
    class CameraCfg(ObservationGroupCfg):
        """Camera observations from both ee-mounted and stationary cameras."""

        over_the_shoulder_view = ObservationTermCfg(
            func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="over_the_shoulder_view")}
        )
        first_person_view = ObservationTermCfg(
            func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="first_person_view")}
        )

        side_view = ObservationTermCfg(func=mdp.camera_rgb, params={"camera_cfg": SceneEntityCfg(name="side_view")})

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = False

    @configclass
    class EnvironmentStateCfg(ObservationGroupCfg):
        object_position = ObservationTermCfg(
            func=mdp.object_position_in_robot_root_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "object_cfg": SceneEntityCfg("cube"),
            },
        )
        target_object_position = ObservationTermCfg(
            func=mdp.goal_position_in_robot_root_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "command_name": "object_goal",
            },
        )

        def __post_init__(self):
            self.concatenate_terms = True

    @configclass
    class StateCfg(ObservationGroupCfg):
        joint_pos = ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        joint_vel = ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        actions = ObservationTermCfg(func=mdp.last_action)

        def __post_init__(self):
            self.concatenate_terms = True

    images: CameraCfg = CameraCfg()
    environment_state: EnvironmentStateCfg = EnvironmentStateCfg()
    state: StateCfg = StateCfg()


@configclass
class VisionTerminationsCfg(LiftTerminationsCfg):
    object_dropping = TerminationTermCfg(
        func=mdp.object_lifted,
        time_out=False,
        params={"maximum_height": 0.3, "object_cfg": SceneEntityCfg("cube")},
    )


@configclass
class LiftVisionEnvCfg(LiftEnvCfg):
    scene: ObjectTableVisionSceneCfg = ObjectTableVisionSceneCfg()
    observations: VisionObservationsCfg = VisionObservationsCfg()
    terminations: VisionTerminationsCfg = VisionTerminationsCfg()
