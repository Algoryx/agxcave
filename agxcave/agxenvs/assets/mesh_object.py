# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from typing import  TYPE_CHECKING

import agx, agxCollide, agxIO, agxOSG

from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.sim.tools import root

if TYPE_CHECKING:
    from .asset_cfg import MeshObjectCfg


class MeshObject(AssetBase):
    """Loads *any* single-body convex mesh according to MeshObjectCfg."""
    cfg: MeshObjectCfg

    def __init__(self, cfg: MeshObjectCfg, sim=None):
        self.sim    = sim
        super().__init__(cfg)

    def _initialize_impl(self):
        sim = self.sim
        cfg = self.cfg
        # 1) Read raw vertices
        reader = agxIO.MeshReader()
        reader.readFile(self.cfg.mesh_file)
        raw_verts = reader.getVertices()

        # 2) Scale them
        sx, sy, sz = self.cfg.scale
        scaled = agx.Vec3Vector()
        for v in raw_verts:
            scaled.append(agx.Vec3(v.x()*sx, v.y()*sy, v.z()*sz))

        # 3) Build a convex collider
        mesh = agxCollide.Convex(scaled, reader.getIndices(), "mesh_object")
        geom = agxCollide.Geometry(mesh)

        # 4) Material & density
        mat = agx.Material(f"mat_{self.cfg.name}")
        mat.getBulkMaterial().setDensity(self.cfg.density)
        geom.setMaterial(mat)
        self._mat = mat

        # 5) Rigid body
        body = agx.RigidBody(geom)
        body.setTransform(self._get_spawn_transform())
        self._body = body
        sim.add(self._body)

    @property
    def body(self):
        return self._body
    
    def get_material(self):
        return self._mat
    
    def get_position(self) -> agx.Vec3:
        """Get the world-space position of the body."""
        return self._body.getPosition()

    def set_position(self, position: agx.Vec3):
        """Set the world-space position of the body."""
        self._body.setPosition(position)

    def get_rotation(self) -> agx.Quat:
        """Get the world-space orientation of the body."""
        return self._body.getRotation()

    def set_rotation(self, rotation: agx.Quat):
        """Set the world-space orientation of the body."""
        self._body.setRotation(rotation)

    def get_pose(self) -> agx.AffineMatrix4x4:
        """Get the full transform (pose) of the body."""
        return self._body.getTransform()

    def set_pose(self, transform: agx.AffineMatrix4x4):
        """Set the full transform (pose) of the body."""
        self._body.setTransform(transform)

    def _create_visual(self):
        # create the OSG node on the scene root, then set its diffuse color
        node = agxOSG.createVisual(self._body, root())
        # cfg.color is a tuple of floats 0–1; OSG expects Vec4f
        r, g, b = self.cfg.color
        agxOSG.setDiffuseColor(node, agx.Vec4f(r, g, b, 1.0))