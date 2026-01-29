from __future__ import annotations

from typing import Literal
from dataclasses import MISSING

from agxcave.agxenvs.utils.configclass import configclass
from .asset_cfg import AssetBaseCfg
from .rigid_body import RigidBody


@configclass
class RigidBodyGeometryCfg:
    """Geometry description for a rigid body."""

    shape: Literal["box", "sphere", "cylinder", "capsule", "mesh"] = "box"
    """Shape type used to build the collider."""

    # Box parameters (full extents)
    size: tuple[float, float, float] = (1.0, 1.0, 1.0)

    # Sphere/cylinder/capsule parameters
    radius: float = 0.5
    height: float = 1.0

    # Mesh parameters
    mesh_file: str | None = None
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)


@configclass
class RigidBodyCfg(AssetBaseCfg):
    """Config for a single rigid body asset."""

    @configclass
    class InitialStateCfg(AssetBaseCfg.InitialStateCfg):
        """Initial state of the rigid body."""

        lin_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        ang_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)

    class_type: type = RigidBody

    geometry: RigidBodyGeometryCfg = RigidBodyGeometryCfg()
    density: float = 1000.0
    color: tuple[float, float, float] = (0.7, 0.7, 0.7)
    cm_frame_visual: bool = False
    motion_control: Literal["dynamics", "kinematics", "static"] = "dynamics"

    init_state: InitialStateCfg = InitialStateCfg()
