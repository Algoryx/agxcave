# Viktor Wiberg | viktor.wiberg@algoryx.com

import torch  # TODO remove later
import agxSDK
import numpy as np
import math
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import EventTermCfg
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    TOOL_TERRAIN_CFG,
    TOOL_PARTICLE_CFG,
    TRACK_TERRAIN_CFG,
    STONE_TERRAIN_CFG,
    STONE_PARTICLE_CFG,
    ContactMaterialParametersCfg,
    ParamDirection,
)
from agxcave.agxenvs.scene.materials.material import TerrainBulkPropertiesCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.assets.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG
from agxcave.agxenvs.ui import JoystickControlCfg
from agxcave.agxenvs.assets import MeshObjectCfg
import agxcave.agxenvs.assets.models.KomatsuExcavator.control_signals as ctrl_sgns
from agxcave.agxenvs.terrains import TerrainModelCfg
from agxcave.agxtasks.manipulation.excavate.mdp import JointActionCfg
from agxcave.agxtasks.manipulation.excavate.mdp import JointActionTerm
import agxcave.agxenvs.mdp as mdp


from agxcave.agxenvs.terrains import GaussianFnCfg


@configclass
class RockCapturingSceneCfg(InteractiveSceneCfg):
    viewer = ViewerCfg(
        eye=(16, 3, 5),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )
    robot = KOMATSU_EXCAVATOR_CFG
    terrain = TerrainModelCfg(
        terrain_material="sand_1",
        height_fn_cfg=GaussianFnCfg(
            amplitude=1,
            center=(0.0, 5.0),
            sigma_x=2.0,
            sigma_y=2.0,
        ),
        render_heights=False,
        render_compaction=True,
    )
    stone = MeshObjectCfg(
        name       = "stone",
        mesh_file  = "models/convex_stones/convex_rock2.obj",
        scale      = (0.0005, 0.0005, 0.0008),
        density    = 2000.0,
        color      = (0.3, 0.3, 0.3),             # dark gray
        init_state = MeshObjectCfg.InitialStateCfg(pos=(2,1,0.2))
    )
    bucket_terrain_cm = TOOL_TERRAIN_CFG
    bucket_particle_cm = TOOL_PARTICLE_CFG
    track_terrain_cm = TRACK_TERRAIN_CFG
    stone_terrain_cm = STONE_TERRAIN_CFG
    stone_particle_cm = STONE_PARTICLE_CFG


@configclass
class ActionCfg:
    boom = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.boom_velocity_input,
        scale=0.1,
        clip=(-0.5, 0.5),
    )
    arm = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.arm_velocity_input,
        scale=0.1,
        clip=(-0.5, 0.5),
    )
    bucket_curl = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_curl_velocity_input,
        scale=0.1,
        clip=None,
    )
    bucket_rot = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_rot_velocty_input,
        scale=0.6,
        clip=(-0.9, 0.9),
    )
    bucket_tilt = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_tilt_velocity_input,
        scale=0.1,
    )


@configclass
class RewardsCfg:
    dummy = RewardTermCfg(
        func=lambda _: torch.tensor(1),
        weight=1.0,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        #joint_dummy = ObservationTermCfg(
        #    func=lambda _: torch.tensor(1),
        #)
        joint_angles = ObservationTermCfg(
            func=mdp.joint_angles,
            params={
                "robot_cfg": SceneEntityCfg(name="robot"),
                "signal_names": ["pos_l_boom_cyl"],
            },
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    # an externally-defined timeout (e.g. after 100 steps)
    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 10000},
    )


@configclass
class EventsCfg:
    randomize_attachment = EventTermCfg(
        func=mdp.reset_joints_from_range,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name="robot"),  # name from SceneCfg
            "position_range": {
                "Scene.excavator.RightBoomPrismatic": (0.15, 0.15),
                "Scene.excavator.ArmPrismatic": (0.4, 0.4),
                "Scene.excavator.BucketPrismatic": (0, 0),
                "Scene.excavator.RightTiltPrismatic": (0, 0),
                "Scene.excavator.TiltRotHinge": (0, 0),
            },
        },
    )
    randomize_terrain_bulk_props = EventTermCfg(
        func=mdp.randomize_terrain_bulk_properties,
        mode="reset",
        params={
            "low": TerrainBulkPropertiesCfg(cohesion=0, friction_angle=np.deg2rad(10)),
            "high": TerrainBulkPropertiesCfg(cohesion=100, friction_angle=np.deg2rad(50)),
        },
    )
    randomize_tool_terrain_cm_params = EventTermCfg(
        func=mdp.randomize_contact_material_parameters,
        mode="reset",
        params={
            "cm_cfg": SceneEntityCfg(name="bucket_terrain_cm"),  # name from SceneCfg
            "low": ContactMaterialParametersCfg(
                friction_coefficient=(0.1, ParamDirection.BOTH_PRIMARY_AND_SECONDARY)
            ),
            "high": ContactMaterialParametersCfg(
                friction_coefficient=(1.0, ParamDirection.BOTH_PRIMARY_AND_SECONDARY)
            ),
        },
    )

    reset_stone = EventTermCfg(
        func=mdp.reset_asset_state_uniform,
        mode="reset",
        params={
            # 1) Tell it which asset is the rock:
            "asset_cfg": SceneEntityCfg(name="stone"),

            # 2) Position ranges for x, y, z:
            "position_range": {
                "x": (.0, .0),
                "y": (5, 5),   # no variation in y
                "z": (1.5, 1.5),   # no variation in z
            },

            # 3) Orientation ranges for roll, pitch, yaw (in radians):
            "orientation_range": {
                "roll":  (0.0,   0.0),    # no roll variation
                "pitch": (0.0,   0.0),    # no pitch variation
                "yaw":   (-math.pi, math.pi),  # full yaw variation
            },
        },
        )
    
@configclass
class JoystickCfg:
    joytick_control = JoystickControlCfg(
        joint_mappings={
            "Boom": JoystickControlCfg.JointAxisMappingCfg(
                axis_id   = 1,
                doc       = "Boom – left stick up/down",
                max_value = 0.5,
                min_value = -0.5,
                deadzone  = 0.1,
            ),
            "Arm": JoystickControlCfg.JointAxisMappingCfg(
                axis_id   = 0,
                doc       = "Arm – left stick left/right",
                max_value = 1.0,
                min_value = -1.0,
                deadzone  = 0.1,
            ),
            "Bucket": JoystickControlCfg.JointAxisMappingCfg(
                axis_id   = 4,        # change to 5 if your pad reports RT on axis 5
                doc       = "Bucket curl – RT",
                max_value = 1.0,
                min_value = -1.0,      # trigger is one-sided
                deadzone  = 0.1,
            ),
            "Bucket_rot": JoystickControlCfg.JointAxisMappingCfg(
                axis_id   = 3,
                doc       = "Bucket rotate – right stick left/right",
                max_value = 1.0,
                min_value = -1.0,
                deadzone  = 0.25,
            ),
            "Bucket_tilt": JoystickControlCfg.JointAxisMappingCfg(
                hat_axis  = 'y',      # up = +1 , down = –1  (or the opposite on some pads)
                max_value = 0.5,
                min_value = -0.5,
                doc       = "Bucket tilt – D-Pad up/down",
            ),
        }
    )


@configclass
class RockCapturingEnvCfg(ManagerBasedEnvCfg):
    # required
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: RockCapturingSceneCfg = RockCapturingSceneCfg()
    actions: ActionCfg = ActionCfg()
    rewards: RewardsCfg = RewardsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 10
    # Optional
    teleoperation: JoystickCfg = JoystickCfg()
    events: EventsCfg = EventsCfg()
    # commands: CommandsCfg = CommandsCfg()
