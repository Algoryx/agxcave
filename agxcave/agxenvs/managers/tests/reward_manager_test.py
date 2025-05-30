# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import math
import torch

# 1) core infra ---------------------------------------------------------
from agxcave.agxenvs import ManagerBasedEnvCfg, ManagerBasedEnv
from agxcave.agxenvs.managers    import ActionManager,RewardTermCfg, RewardManager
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
    stone_cfg2 = MeshObjectCfg(
        name       = "stone2",
        mesh_file  = "models/convex_stones/convex_rock2.obj",
        scale      = (0.001, 0.001, 0.005),
        density    = 2000.0,
        color      = (0.3, 0.3, 0.3),             # dark gray
        init_state = MeshObjectCfg.InitialStateCfg(pos=(2,1,5))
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

@configclass
# --------------- scene / basic blocks -----------------------------------
class RobotPushingEnvCfg(ManagerBasedEnvCfg):
    scene        = PushSceneCfg          # <- just the scene
    observations = None                   # handled by stub
    actions      = ActionCfg             # real ActionManager
    rewards      = costs = commands = terminations = None
    sim          = SimulationCfg(dt=1/120, headless=False)
    decimation   = 1


# 4) run the demo -------------------------------------------------------
if __name__ == "__main__":
    # create global sim & scene
    robot = RobotPushingEnvCfg()
    sim_ctx = SimulationContext(robot.sim)
    scene   = InteractiveScene(PushSceneCfg)
    # action manager controlling *this* scene

    act_man = ActionManager(ActionCfg(), env=scene)
    rew_man = RewardManager(RewardsCfg(), env=scene)

    print("active_terms", rew_man.active_terms)

    #### The following part is only to run the env ang genrate actions
    robot_name   = "robot"
    actuated_hinge_count = len(ActionCfg.joint_velocity.joint_names)
    physics_dt   = sim_ctx.dt
    total_time   = 10.0                         # seconds
    n_steps      = int(total_time / physics_dt)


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

    # At episode end, print episode reward summary
    episode_sums = rew_man.reset()
    print("Episode reward sums:", episode_sums)