# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import math
import torch
import numpy as np

# 1) core infra ---------------------------------------------------------
from agxcave.agxenvs import ManagerBasedEnvCfg, ManagerBasedEnv
from agxcave.agxenvs.managers    import ActionManager, RewardManager, ObservationManager
from agxcave.agxenvs.managers    import RewardTermCfg
from agxcave.agxenvs.managers    import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxtasks.manipulation.push.mdp import JointVelocityActionCfg
from agxcave.agxenvs.sim     import SimulationCfg, SimulationContext
from agxcave.agxenvs.scene   import InteractiveSceneCfg, InteractiveScene
from agxcave.agxenvs.assets.robot_cfg import GENERIC_ROBOT_CFG
from agxcave.agxenvs.assets.cart_cfg  import CART_CFG
from agxcave.agxenvs.assets import MeshObjectCfg
from agxcave.agxenvs.terrains         import TerrainGeneratorCfg, FlatTerrainCfg
from agxcave.agxenvs.common           import VIEWER_CFG
from agxcave.agxenvs.utils.configclass import configclass
import agxcave.agxtasks.manipulation.push.mdp as mdp
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.utils.noise import AdditiveUniformNoiseCfg as Unoise
from agxcave.agxenvs.sensors import CameraSensorCfg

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
        # This is the camera’s position in world coordinates (x, y, z).
        eye = ( 1.0, -3.0,  2.0), 
        # This specifies the point in world coordinates that the camera is looking toward.
        center =( 1.0,  0.0,  1.0),
        # (0, 0, 1) means the positive Z‐axis is up (so the camera’s image won’t be tilted).
        up = ( 0.0,  0.0,  1.0),
        # narrower FOV = more “zoom” effect
        fovy       = 50.0, 
        depth_camera=False     
    )

    camera_depth = CameraSensorCfg(
        # This is the camera’s position in world coordinates (x, y, z).
        eye = ( 1.0, -3.0,  2.0), 
        # This specifies the point in world coordinates that the camera is looking toward.
        center =( 1.0,  0.0,  1.0),
        # (0, 0, 1) means the positive Z‐axis is up (so the camera’s image won’t be tilted).
        up = ( 0.0,  0.0,  1.0),
        # narrower FOV = more “zoom” effect
        fovy       = 50.0,        
        depth_camera = True
    )


# 2) action-manager configuration --------------------------------------
@configclass
class ActionCfg:
    # a single 1-D term that controls hinge "bottomMiddle"
    joint_velocity = JointVelocityActionCfg(
        asset_name="robot",
        joint_names=["bottomMiddle","middleTop"],            # MUST match GenericRobot.hinge name
        scale       = 0.5,                # rad/s per unit action
        offset      = 0.0,
        clip        = {"bottomMiddle": (-0.5,0.5),"middleTop": (-1.0,1.0)},
        use_default_offset = False,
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
# --------------- scene / basic blocks -----------------------------------
class RobotPushingEnvCfg(ManagerBasedEnvCfg):
    scene        = PushSceneCfg          # <- just the scene
    observations = ObservationsCfg                   # handled by stub
    actions      = ActionCfg             # real ActionManager
    rewards      = costs = commands = terminations = None
    sim          = SimulationCfg(dt=1/120, headless=False)
    decimation   = 1


# 4) run the demo -------------------------------------------------------
if __name__ == "__main__":
    # create global sim & scene
    #robot = RobotPushingEnvCfg
    sim_ctx = SimulationContext(SimulationCfg(dt=1/120, headless=False))
    print("has gui", sim_ctx.has_gui)
    print("sim_ctx.sim",sim_ctx.sim)
    print("sim_ctx.app",sim_ctx.app)
    sim_ctx.reset()
    scene   = InteractiveScene(PushSceneCfg, sim=sim_ctx.sim, app=sim_ctx.app)
    act_man = ActionManager(ActionCfg(), env=scene)
    rew_man = RewardManager(RewardsCfg(), env=scene)
    print("reward active_terms", rew_man.active_terms)

    obs_man = ObservationManager(ObservationsCfg(), env=scene)
    print("observation active_terms", obs_man.active_terms)

    #### The following part is only to run the env ang genrate actions
    robot_name   = "robot"
    actuated_hinge_count = len(ActionCfg.joint_velocity.joint_names)
    physics_dt   = sim_ctx.dt
    total_time   = 3.0                         # seconds
    n_steps      = int(total_time / physics_dt)
    camera_frames = []
    for i in range(n_steps):
        t = i * physics_dt

        if actuated_hinge_count == 1:
            # Control one joint
            vel = math.sin(2 * math.pi * 0.2 * t)
            action_vec = torch.tensor([vel], dtype=torch.float32)
        elif actuated_hinge_count == 2:
            # Control two joints
            vel_0 = math.sin(2 * math.pi * 0.2 * t)
            vel_1 = math.sin(2 * math.pi * 0.33 * t + math.pi / 4)
            action_vec = torch.tensor([vel_0, vel_1], dtype=torch.float32)
        else:
            raise NotImplementedError(f"Control for {actuated_hinge_count} joints is not implemented. Add your case here.")

        act_man.process_action(action_vec)
        act_man.apply_action()
        scene.update(physics_dt)
        sim_ctx.step(render=True)

        # Compute and print reward at each step
        step_reward = rew_man.compute(physics_dt)
        print(f"[{i}] Reward: {step_reward:.4f}")
        
        # Compute & print observation
        obs = obs_man.compute()       # returns dict[group_name → tensor or dict]
        policy_obs = obs["policy"]    # because you only have one group
        rgb_t   = obs["camera"]["rgb"].squeeze(0)      # (3,H,W) float32 [0,1]
        depth_t = obs["camera"]["depth"].squeeze(0)    # (1,H,W) float32  metres
        # If needed, remove batch dimension:
        # -------- RGB ----------------------------------------------------------
        rgb_np = (rgb_t
                .permute(1, 2, 0)        # (H,W,3)
                .cpu().numpy() * 255.0)  # [0,255]
        rgb_np = rgb_np.astype(np.uint8)

        # -------- Depth → grey -------------------------------------------------
        d_np  = depth_t.squeeze(0).cpu().numpy()       # (H,W)
        # quick normalisation per-frame (0-255):
        d_min, d_max = d_np.min(), d_np.max()
        rng = max(d_max - d_min, 1e-6)                 # avoid /0
        d_vis = ((d_np - d_min) / rng * 255.0).astype(np.uint8)
        d_vis = np.repeat(d_vis[..., None], 3, axis=2) # (H,W,3)

        # -------- concat & store -----------------------------------------------
        frame = np.concatenate([rgb_np, d_vis], axis=1)  # (H, 2W, 3)
        camera_frames.append(frame)
        # 4) if you want to flatten / convert to list
        if isinstance(policy_obs, dict):
            # non-concatenated: print each term
            ja = policy_obs["joint_angles"].cpu().tolist()
            jv = policy_obs["joint_velocities"].cpu().tolist()
            tx = policy_obs["tool_pos_xz"].cpu().tolist()
            print(f"    joint_angles:     {ja}")
            print(f"    joint_velocities: {jv}")
            print(f"    tool_pos_xz:      {tx}")
        else:
            # concatenated: print the whole vector
            print("vec:", policy_obs.cpu().numpy().tolist())

    # At episode end, print episode reward summary
    episode_sums = rew_man.reset()
    print("Episode reward sums:", episode_sums)

    import imageio

    # After simulation loop:
    output_path = "simulation_camera.mp4"
    fps = int(1 / physics_dt)  # frames per second based on simulation dt

    with imageio.get_writer(output_path, fps=fps) as writer:
        for frame in camera_frames:
            # frame is a NumPy array of shape (H, W, 3), dtype uint8
            writer.append_data(frame)

    print(f"Video written to: {output_path}")