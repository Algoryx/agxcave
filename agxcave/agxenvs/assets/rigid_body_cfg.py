from __future__ import annotations

from pathlib import Path
from typing import Literal

from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg
from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .asset_cfg import AssetBaseCfg
from .rigid_body import (
    BoxRigidBody,
    CapsuleRigidBody,
    CylinderRigidBody,
    MeshRigidBody,
    OpenPlxRigidBody,
    RigidBody,
    SphereRigidBody,
)


@configclass
class RigidBodyCfg(AssetBaseCfg):
    """Config for a single rigid body asset."""

    # TODO: This should be placed somewhere else. Outside of this scope.
    @configclass
    class InitialStateCfg(AssetBaseCfg.InitialStateCfg):
        """Initial state of the rigid body."""

        lin_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        ang_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)

    class_type: type[RigidBody] = MISSING
    material_name: str = MISSING

    density: None | float = 1000.0
    color: tuple[float, float, float] = (0.7, 0.7, 0.7)
    enable_collisions: bool = True
    visible: bool = True
    texture_file: str | Path | None = None
    texture_scale: tuple[float, float] = (1.0, 1.0)
    texture_repeat: bool = True
    cm_frame_visual: bool = False
    motion_control: Literal["dynamics", "kinematics", "static"] = "dynamics"

    init_state: InitialStateCfg = InitialStateCfg()


@configclass
class BoxRigidBodyCfg(RigidBodyCfg):
    """Config for a box-shaped rigid body."""

    class_type: type[BoxRigidBody] = BoxRigidBody
    size: tuple[float, float, float] = (1.0, 1.0, 1.0)
    material_name = "BoxMaterial"


@configclass
class SphereRigidBodyCfg(RigidBodyCfg):
    """Config for a sphere-shaped rigid body."""

    class_type: type[SphereRigidBody] = SphereRigidBody
    radius: float = 0.5
    material_name = "SphereMaterial"


@configclass
class CylinderRigidBodyCfg(RigidBodyCfg):
    """Config for a cylinder-shaped rigid body."""

    class_type: type[CylinderRigidBody] = CylinderRigidBody
    radius: float = 0.5
    height: float = 1.0
    material_name = "CylinderMaterial"


@configclass
class CapsuleRigidBodyCfg(RigidBodyCfg):
    """Config for a capsule-shaped rigid body."""

    class_type: type[CapsuleRigidBody] = CapsuleRigidBody
    radius: float = 0.5
    height: float = 1.0
    material_name = "CapsuleMaterial"


@configclass
class MeshRigidBodyCfg(RigidBodyCfg):
    """Config for a mesh-based rigid body."""

    class_type: type[MeshRigidBody] = MeshRigidBody
    mesh_file: Path = MISSING
    mesh_type: Literal["trimesh", "convex"] = "trimesh"
    """Collision mesh representation. "convex" builds the mesh's convex hull."""
    visual_mesh_file: Path | None = None
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    material_name = "MeshMaterial"


@configclass
class OpenPlxRigidBodyCfg(RigidBodyCfg):
    """Config for a single rigid body loaded from a named OpenPLX body."""

    class_type: type[OpenPlxRigidBody] = OpenPlxRigidBody
    plx_cfg: OpenPLXLoadCfg = MISSING
    body_name: str = MISSING
    density: float | None = None

    def __post_init__(self):
        if self.density is not None:
            raise ValueError(
                "OpenPlxRigidBodyCfg does not support density: mass properties are defined by the loaded OpenPLX model. "
                "Remove the density setting from this configuration."
            )
