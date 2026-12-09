from __future__ import annotations

import sys
from typing import Literal

import agxRender
import agxSDK
from agxPythonModules.agxRender.environment import create_or_set_script_context

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg
from agxcave.agxenvs.assets.rigid_body_collection_cfg import RigidBodyCollectionCfg
from agxcave.agxenvs.assets.brick_wall.brick_wall import BrickWall
from agxcave.agxenvs.assets.asset_cfg import AssetBaseCfg


@configclass
class BrickWallCfg(RigidBodyCollectionCfg):
    """Config for a brick wall built from rigid body boxes."""

    class_type: type[BrickWall] = BrickWall

    rows: int = 5
    cols: int = 10
    box_size: tuple[float, float, float] = (0.2, 0.1, 0.1)
    gap: float = 0.0
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    stagger: bool = True
    stagger_fraction: float = 0.5

    density: float = 1000.0
    color: tuple[float, float, float] = (0.7, 0.2, 0.2)
    motion_control: Literal["dynamics", "kinematics", "static"] = "dynamics"

    def base_body_cfg(self) -> BoxRigidBodyCfg:
        return BoxRigidBodyCfg(
            size=self.box_size,
            density=self.density,
            color=self.color,
            motion_control=self.motion_control,
        )


if __name__ == "__main__":

    def build_scene():
        brick_wall = BrickWall(
            BrickWallCfg(init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, 3), rot=(0.0, 0.0, 0.74, 0.74)))
        )
        brick_wall.reset()

    sim = agxSDK.Simulation()
    create_or_set_script_context(sim)
    build_scene()
    app = agxRender.Application()
    if not app.parseArgumentList(sys.argv):
        raise RuntimeError("agxRender.Application.parseArgumentList failed")
    app.options().simulation = sim
    if not app.run():
        raise RuntimeError("agxRender.Application.run failed")
