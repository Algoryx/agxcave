# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from agxcave.agxenvs.sim     import SimulationCfg, SimulationContext
from agxcave.agxenvs.scene   import InteractiveSceneCfg, InteractiveScene
from agxcave.agxenvs.assets.robot_cfg import GENERIC_ROBOT_CFG
from agxcave.agxenvs.assets.cart_cfg  import CART_CFG
from agxcave.agxenvs.terrains         import TerrainGeneratorCfg, FlatTerrainCfg
from agxcave.agxenvs.common           import VIEWER_CFG
from agxcave.agxenvs.utils.configclass import configclass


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

if __name__ == "__main__":
    # 1) create global sim (with a window)
    sim_ctx = SimulationContext(SimulationCfg(headless=False))

    # 2) build scene (no sim argument!)
    scene   = InteractiveScene(PushSceneCfg)
    print(scene.assets)
    robot = scene.get_asset("robot")
    cart  = scene.get_asset("cart")
    print("[INFO] robot OK?", robot is not None, "cart OK?", cart is not None)
    # 3) run 240 physics steps (~2 s)
    for _ in range(int(2 / sim_ctx.dt)):
        scene.update(sim_ctx.dt)
        sim_ctx.step(render=True)
        print(f"[INFO] Robot hinge ‘{robot.cfg.action_joints[0]}’ angle is {robot.get_joint_speed(robot.cfg.action_joints[0]): .3f}")


    sim_ctx.close()