# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import math

# 1) core infra ---------------------------------------------------------
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.managers    import RewardTermCfg
from agxcave.agxenvs.managers    import TerminationTermCfg
from agxcave.agxenvs.managers    import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers    import EventTermCfg
from agxcave.agxtasks.manipulation.push.mdp import JointTorqueActionCfg
from agxcave.agxenvs.sim     import SimulationCfg
from agxcave.agxenvs.scene   import InteractiveSceneCfg
from agxcave.agxenvs.assets.robot_cfg import GENERIC_ROBOT_CFG
from agxcave.agxenvs.assets           import MeshObjectCfg
from agxcave.agxenvs.terrains         import TerrainGeneratorCfg, FlatTerrainCfg
from agxcave.agxenvs.common           import VIEWER_CFG
from agxcave.agxenvs.ui import KeyboardControlCfg
from agxcave.agxenvs.sensors          import CameraSensorCfg
from agxcave.agxenvs.utils.configclass import configclass
import agxcave.agxtasks.manipulation.push.mdp as mdp
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.utils.noise import AdditiveUniformNoiseCfg as Unoise

@configclass
class ReachSceneCfg(InteractiveSceneCfg):
    viewer  = VIEWER_CFG
    robot   = GENERIC_ROBOT_CFG
    terrain = TerrainGeneratorCfg(
        terrain_type="generator",
        terrain_generator=FlatTerrainCfg(
            terrain_size_x=30,
            terrain_size_y=30,
            element_size=0.2,
            terrain_material="DIRT_1",
            height=0.0
        )    
    )   
    #camera_rgb = CameraSensorCfg(
    #    eye = ( 1.0, -3.0,  2.0), 
    #    center =( 1.0,  0.0,  1.0),
    #    up = ( 0.0,  0.0,  1.0),
    #    fovy       = 50.0, 
    #    depth_camera=False)
    #
    #camera_depth = CameraSensorCfg(
    #    eye = ( 1.0, -3.0,  2.0), 
    #    center =( 1.0,  0.0,  1.0),
    #    up = ( 0.0,  0.0,  1.0),
    #    fovy       = 50.0,        
    #    depth_camera = True
    #)

   #stone = MeshObjectCfg(
   #    name       = "stone",
   #    mesh_file  = "models/convex_stones/convex_rock2.obj",
   #    scale      = (0.0005, 0.0005, 0.0008),
   #    density    = 2000.0,
   #    color      = (0.3, 0.3, 0.3),             # dark gray
   #    init_state = MeshObjectCfg.InitialStateCfg(pos=(2,1,0.2))
   #)

@configclass
class CommandsCfg:
    """Command terms for the MDP."""
    ee_pose = mdp.UniformPositionCommandCfg(
        asset_name="robot",
        tool_name="tool",
        resampling_time_range=(4.0, 4.0),
        debug_vis=True,
        ranges=mdp.UniformPositionCommandCfg.Ranges(
            x=(2.0, 2.0),
            y=(0., 0.),
            z=(0.15, 0.5),
        ),
    )

# 3) action-manager configuration --------------------------------------
@configclass
class ActionCfg:
    # a single 1-D term that controls hinge "bottomMiddle"
    joint_torque = JointTorqueActionCfg(
        asset_name="robot",
        joint_names=["bottomMiddle","middleTop"], # MUST match GenericRobot.hinge name
        max_torque = (50.0, 50.0)            
    )

# 4) reward-manager configuration --------------------------------------

@configclass
class RewardsCfg:
    robot_reach = RewardTermCfg(
        func=mdp.tool_reach_reward,
        weight=1000.0,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "command_name": "ee_pose"
        }
    )

# 5) observation-manager configuration --------------------------------------
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        """Concatenated observation vector for the SAC policy."""

        joint_angles = ObservationTermCfg(
            func   = mdp.joint_angles,
            params = dict(
                robot_cfg = SceneEntityCfg(
                    name="robot",
                    joint_names=["bottomMiddle","middleTop"]
                )
            ),
            noise=Unoise(n_min=-0.1, n_max=0.1)
        )
        joint_velocities = ObservationTermCfg(
            func   = mdp.joint_velocities,
            params = dict(
                robot_cfg = SceneEntityCfg(
                    name="robot",
                    joint_names=["bottomMiddle","middleTop"]
                )
            )
        )
        tool_pos_xz = ObservationTermCfg(
            func   = mdp.tool_pos_xz,
            params = dict(
                robot_cfg = SceneEntityCfg(name="robot")
            )
        )

        pose_command = ObservationTermCfg(func=mdp.generated_commands, 
            params=dict(
                command_name = "ee_pose"
            )
        )


        # Optional: group settings
        def __post_init__(self):
            self.enable_corruption = True      # no noise
            self.concatenate_terms = True       # concat all outputs


    @configclass
    class CameraCfg(ObservationGroupCfg):
        rgb = ObservationTermCfg(
            func   = mdp.camera_rgb,                 # helper from step 2
            params = dict(camera_cfg= SceneEntityCfg(name="camera_rgb"))# matches attr on scene
        )

        depth = ObservationTermCfg(
            func   = mdp.camera_depth,                 # helper from step 2
            params = dict(camera_cfg= SceneEntityCfg(name="camera_depth"))# matches attr on scene
        )
        def __post_init__(self):
            self.concatenate_terms = False   # keep images separate

    # Single observation group consumed by the policy network
    policy: PolicyCfg = PolicyCfg()
    #camera: CameraCfg = CameraCfg()

# 6) termination-manager configuration --------------------------------------
@configclass
class TerminationsCfg:
    # an externally-defined timeout (e.g. after 500 steps)
    max_steps= TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 300},
    )

# 6) event-manager configuration --------------------------------------
@configclass
class EventsCfg:
    # 1) Position + orientation randomization (no geometry change)
    reset_stone = EventTermCfg(
            func=mdp.reset_asset_state_uniform,
            mode="reset",
            params={
                # 1) Tell it which asset is the rock:
                "asset_cfg": SceneEntityCfg(name="stone"),

                # 2) Position ranges for x, y, z:
                "position_range": {
                    "x": (2.5, 4.5),
                    "y": (0.5, 0.5),   # no variation in y
                    "z": (0.5, 0.5),   # no variation in z
                },

                # 3) Orientation ranges for roll, pitch, yaw (in radians):
                "orientation_range": {
                    "roll":  (0.0,   0.0),    # no roll variation
                    "pitch": (0.0,   0.0),    # no pitch variation
                    "yaw":   (-math.pi, math.pi),  # full yaw variation
                },
            },
        )
    
    # 2) Geometry randomization: swap among several meshes, sample scale ∈ [0.001, 0.002]
    randomize_stone_geometry = EventTermCfg(
        func=mdp.randomize_asset_geometry,
        mode="reset",
        params={
            # Tell it which MeshObject to operate on:
            "asset_cfg": SceneEntityCfg(name="stone"),

            # List of possible .obj files for the stone. Replace these paths
            # with the actual files you have on disk:
            "asset_mesh_paths": [
                "models/convex_stones/convex_rock2.obj",
                "models/convex_stones/convex_rock3.obj",
                "models/convex_stones/convex_rock4.obj",
            ],

            # Uniformly sample a scalar scale ∈ [0.001, 0.002].
            # Each chosen mesh will be scaled by that same scalar on X/Y/Z.
            "scale_range": (0.001, 0.002),
        },
    )

# 7) keyboard-manager configuration --------------------------------------
@configclass
class KeyboardCfg:
    keyboard_control = KeyboardControlCfg(
        joint_mappings={
            "bottomMiddle": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive='s',
                key_negative='x',
                doc="Bottom Middle Joint - 's'/'x' for positive/negative",
                max_value=1.0,
                min_value=-1.0
            ),
            "middleTop": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive='a',
                key_negative='d',
                doc="Middle Top Joint - 'a'/'d' for positive/negative",
                max_value=1.0,
                min_value=-1.0
            )
        }
    )

@configclass
class RobotPushingEnvCfg(ManagerBasedEnvCfg):
    scene: ReachSceneCfg = ReachSceneCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionCfg = ActionCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    teleoperation: KeyboardCfg = KeyboardCfg()
    #events: EventsCfg = EventsCfg()
    sim: SimulationCfg = SimulationCfg(dt=1/120, headless=False)
    decimation: int = 2