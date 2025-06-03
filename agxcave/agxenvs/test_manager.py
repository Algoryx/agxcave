# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import math
import torch
import numpy as np
import imageio

# 1) core infra ---------------------------------------------------------
from agxcave.agxenvs import ManagerBasedEnvCfg, ManagerBasedEnv
from agxcave.agxenvs.managers    import RewardTermCfg
from agxcave.agxenvs.managers    import TerminationTermCfg
from agxcave.agxenvs.managers    import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers    import EventTermCfg
from agxcave.agxtasks.manipulation.push.mdp import JointTorqueActionCfg
from agxcave.agxenvs.sim     import SimulationCfg
from agxcave.agxenvs.scene   import InteractiveSceneCfg
from agxcave.agxenvs.assets.robot_cfg import GENERIC_ROBOT_CFG
from agxcave.agxenvs.assets.cart_cfg  import CART_CFG
from agxcave.agxenvs.assets           import MeshObjectCfg
from agxcave.agxenvs.terrains         import TerrainGeneratorCfg, FlatTerrainCfg
from agxcave.agxenvs.common           import VIEWER_CFG
from agxcave.agxenvs.sensors          import CameraSensorCfg
from agxcave.agxenvs.utils.configclass import configclass
import agxcave.agxtasks.manipulation.push.mdp as mdp
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.utils.noise import AdditiveUniformNoiseCfg as Unoise

@configclass
class PushSceneCfg(InteractiveSceneCfg):
    viewer  = VIEWER_CFG
    robot   = GENERIC_ROBOT_CFG
    cart    = CART_CFG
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
    camera_rgb = CameraSensorCfg(
        eye = ( 1.0, -3.0,  2.0), 
        center =( 1.0,  0.0,  1.0),
        up = ( 0.0,  0.0,  1.0),
        fovy       = 50.0, 
        depth_camera=False)
    
    camera_depth = CameraSensorCfg(
        eye = ( 1.0, -3.0,  2.0), 
        center =( 1.0,  0.0,  1.0),
        up = ( 0.0,  0.0,  1.0),
        fovy       = 50.0,        
        depth_camera = True
    )

    stone = MeshObjectCfg(
        name       = "stone",
        mesh_file  = "models/convex_stones/convex_rock2.obj",
        scale      = (0.0005, 0.0005, 0.0008),
        density    = 2000.0,
        color      = (0.3, 0.3, 0.3),             # dark gray
        init_state = MeshObjectCfg.InitialStateCfg(pos=(2,1,0.2))
    )


# 2) action-manager configuration --------------------------------------
@configclass
class ActionCfg:
    # a single 1-D term that controls hinge "bottomMiddle"
    joint_velocity = JointTorqueActionCfg(
        asset_name="robot",
        joint_names=["bottomMiddle","middleTop"],            # MUST match GenericRobot.hinge name
    )

# 3) reward-manager configuration --------------------------------------

@configclass
class RewardsCfg:
    robot_push_reward_cfg = RewardTermCfg(
        func=mdp.robot_push_reward,
        weight=1000.0,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "cart_cfg": SceneEntityCfg("cart")
        }
    )

# 4) observation-manager configuration --------------------------------------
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
    camera: CameraCfg = CameraCfg()


@configclass
class TerminationsCfg:
    # an externally-defined timeout (e.g. after 500 steps)
    max_steps= TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 300},
    )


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


@configclass
class RobotPushingEnvCfg(ManagerBasedEnvCfg):
    scene: PushSceneCfg = PushSceneCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionCfg = ActionCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    sim: SimulationCfg = SimulationCfg(dt=1/120, headless=False)
    decimation: int = 1


if __name__ == "__main__":

    cfg = RobotPushingEnvCfg()
    env = ManagerBasedEnv(cfg=cfg, render_mode="human")


    #########################################################
    ### The following part in only for testing
    robot_name   = "robot"
    actuated_hinge_count = len(ActionCfg.joint_velocity.joint_names)
    physics_dt   = env._sim_ctx.dt
    total_time   = 8.0                         # seconds per episode
    n_steps      = int(total_time / physics_dt)
    n_episodes   = 3
    # Reduce torque amplitude (in [-1,1], but scale down for safety)
    camera_frames = []
    amplitude    = 0.01
    noise_std = 0.01   # standard deviation of noise

    for episode in range(n_episodes):
        obs, info = env.reset()
        print("the stone pose",env.scene.assets["stone"].get_pose())
        for step in range(n_steps):
            t = env.step_count * physics_dt

            if actuated_hinge_count == 2:
                tau_0 = amplitude * math.sin(2 * math.pi * 0.2 * t)
                tau_1 = amplitude * math.sin(2 * math.pi * 0.33 * t + math.pi / 4)
                action = np.array([tau_0, tau_1], dtype=np.float32)
            else:
                # adapt as needed for one joint
                action = np.array([amplitude * math.sin(2 * math.pi * 0.2 * t)], dtype=np.float32)
            
            # Add Gaussian noise
            noise = np.random.normal(0, noise_std, size=action.shape)
            action_noisy = action + noise

            # Convert to torch
            action_vec = torch.tensor(action_noisy, dtype=torch.float32)
            
            obs, reward, terminated, truncated, info = env.step(action_vec)
            done = terminated or truncated
            if env.step_count % 10 == 0:
                print(f"Step {env.step_count:3d}  reward={reward:.3f}  done={done}")

            policy_obs = obs["policy"]
            rgb_t   = obs["camera"]["rgb"].squeeze(0)
            depth_t = obs["camera"]["depth"].squeeze(0)
            rgb_np = (rgb_t.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            d_np  = depth_t.squeeze(0).cpu().numpy()
            d_min, d_max = d_np.min(), d_np.max()
            rng = max(d_max - d_min, 1e-6)
            d_vis = ((d_np - d_min) / rng * 255.0).astype(np.uint8)
            d_vis = np.repeat(d_vis[..., None], 3, axis=2)
            frame = np.concatenate([rgb_np, d_vis], axis=1)
            camera_frames.append(frame)

           #if env.step_count % 10 == 0:
           #    if isinstance(policy_obs, dict):
           #        ja = policy_obs["joint_angles"].cpu().tolist()
           #        jv = policy_obs["joint_velocities"].cpu().tolist()
           #        tx = policy_obs["tool_pos_xz"].cpu().tolist()
           #        print(f"    joint_angles:     {ja}")
           #        print(f"    joint_velocities: {jv}")
           #        print(f"    tool_pos_xz:      {tx}")
           #    else:
           #        print("vec:", policy_obs.cpu().numpy().tolist())

            if done:
                break

    output_path = "simulation_camera.mp4"
    fps = int(1 / physics_dt)

    with imageio.get_writer(output_path, fps=fps) as writer:
        for frame in camera_frames:
            writer.append_data(frame)

    print(f"Video written to: {output_path}")
    env.close()