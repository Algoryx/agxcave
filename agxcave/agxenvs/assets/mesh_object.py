# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from typing import TYPE_CHECKING
import random

import agx
import agxIO
import agxOSG
import agxCollide
import agxSDK
from agxPythonModules.utils.environment import root, simulation

from agxcave.agxenvs.assets.asset_base import AssetBase


if TYPE_CHECKING:
    from .asset_cfg import MeshObjectCfg


class MeshObject(AssetBase):
    """Loads *any* single-body convex mesh according to MeshObjectCfg,
    and allows dynamic replacement of its geometry without duplicating code."""

    cfg: MeshObjectCfg

    def __init__(self, cfg: MeshObjectCfg):
        super().__init__(cfg)

    def _initialize_impl(self):
        """
        Called once at scene-build time. We build the initial geometry from self.cfg.mesh_file,
        attach it to a new RigidBody, and add that body to the AGX sim.
        """
        sim = simulation()

        # Build the initial Convex shape (reads + scales via self.cfg.scale)
        initial_convex = self._build_convex_shape(self.cfg.mesh_file)

        # Wrap that Convex in a Geometry, then create material & set density
        geom = agxCollide.Geometry(initial_convex)
        mm: agxSDK.MaterialManager = simulation().getMaterialManager()
        self._mat: agx.Material = mm.getMaterial(self.cfg.material_name)  # type: ignore
        if self._mat is None:
            self._mat = agx.Material(self.cfg.material_name)
        self._mat.getBulkMaterial().setDensity(self.cfg.density)
        geom.setMaterial(self._mat)

        # Create the rigid body, place at spawn‐transform, and add to sim
        body = agx.RigidBody(geom)
        body.setTransform(self._get_spawn_transform())
        self._body = body
        sim.add(self._body)

    def _build_convex_shape(
        self, mesh_file: str, scale_range: tuple[float, float] | None = None
    ) -> agxCollide.Geometry:
        """
        1) Read raw vertices + indices from `mesh_file`.
        2) If `scale_range` is given, sample a uniform scalar s ∈ [min, max],
           and set scale_vec = (s, s, s). Otherwise, use self.cfg.scale = (sx, sy, sz).
        3) Scale each vertex accordingly.
        4) Build a new agxCollide.Convex from scaled vertices + indices.
        5) Wrap that Convex in a Geometry and return it.

        Args:
            mesh_file:    Path to an .obj/.ply/.stl file.
            scale_range:  If not None, a tuple (min_scale, max_scale). We sample
                          one scalar uniformly and use it for all three axes.
                          If None, we use self.cfg.scale instead.
        Returns:
            A fresh agxCollide.Geometry with a convex collider inside.
        """
        # (1) Read raw vertices via MeshReader
        reader = agxIO.MeshReader()
        reader.readFile(mesh_file)
        raw_vertices = reader.getVertices()  # Vec3Vector
        indices = reader.getIndices()  # index buffer

        # (2) Determine scale_vec
        if scale_range is not None:
            min_s, max_s = scale_range
            s_uniform = random.uniform(min_s, max_s)
            scale_vec = agx.Vec3(s_uniform, s_uniform, s_uniform)
        else:
            sx, sy, sz = self.cfg.scale
            scale_vec = agx.Vec3(sx, sy, sz)

        # (3) Scale each vertex
        scaled = agx.Vec3Vector()
        for v in raw_vertices:
            scaled.append(agx.Vec3.mul(v, scale_vec))

        # (4) Build a new Convex collider
        convex_shape = agxCollide.Convex(scaled, indices, f"convex_{self.cfg.name}")
        return convex_shape

    @property
    def body(self):
        return self._body

    # ------------------------------------------------------------
    # Existing getters and setters (unchanged)
    # ------------------------------------------------------------
    def get_material(self, name: str) -> agx.Material:
        if name != self.cfg.material_name:
            raise KeyError(name)
        return self._mat

    def get_position(self) -> agx.Vec3:
        """Get the world-space com position of the body."""
        return self._body.getCmPosition()

    def get_rotation(self) -> agx.Quat:
        """Get the world-space orientation com quaternion of the body."""
        return self._body.getRotation()

    def get_pose(self) -> agx.AffineMatrix4x4:
        """Get the full cm transform (pose) of the body."""
        return self._body.getCmTransform()

    def set_position(self, x: float, y: float, z: float) -> None:
        """
        Set the world-space center-of-mass position of the body.

        Args:
            x: X coordinate in world units.
            y: Y coordinate in world units.
            z: Z coordinate in world units.
        """
        new_pos = agx.Vec3(x, y, z)
        self._body.setCmPosition(new_pos)

    def set_orientation(self, roll: float, pitch: float, yaw: float) -> None:
        """
        Set the world‐space orientation of the body via Euler angles.

        Args:
            roll:  Rotation about the body's local X axis (radians).
            pitch: Rotation about the body's local Y axis (radians).
            yaw:   Rotation about the body's local Z axis (radians).
        """
        euler = agx.EulerAngles(roll, pitch, yaw)
        self._body.setCmRotation(euler)

    def set_root_pose(
        self,
        pos: tuple[float, float, float],
        rot: tuple[float, float, float, float],
    ) -> None:
        agx_pos = agx.Vec3(*pos)
        self._body.setCmPosition(agx_pos)
        self._body.setCmRotation(agx.Quat(*rot))

    def set_root_velocity(
        self,
        lin_vel: tuple[float, float, float],
        ang_vel: tuple[float, float, float],
    ) -> None:
        self._body.setVelocity(agx.Vec3(*lin_vel))
        self._body.setAngularVelocity(agx.Vec3(*ang_vel))

    def set_pose(self, x: float, y: float, z: float, roll: float, pitch: float, yaw: float) -> None:
        """
        Convenience function to set both position and orientation in a single call,
        then zero velocities. All logic is AGX calls internally; the event manager
        simply provides numeric arguments.
        """
        self.set_orientation(roll, pitch, yaw)
        self.set_position(x, y, z)
        self.set_root_velocity((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    def _create_visual(self):
        """Attach an OSG node to visualize this body, then color it."""
        node = agxOSG.createVisual(self._body, root())
        r, g, b = self.cfg.color  # cfg.color is a tuple of floats in [0,1]
        agxOSG.setDiffuseColor(node, agx.Vec4f(r, g, b, 1.0))
        if self.cfg.cm_frame_visual:
            agxOSG.createAxes(self._body, self._body.getCmFrame().getLocalMatrix(), root(), 1)

    def reset(self):
        pass

    # ------------------------------------------------------------
    # NEW: geometry‐replacement methods (no duplication)
    # ------------------------------------------------------------
    def replace_geometry_from_mesh(self, mesh_file: str, scale_range: tuple[float, float] | None = None) -> None:
        """
        1) Build a fresh Convex via _build_convex_shape(mesh_file, scale_range)
        2) shallowCopy() that Convex to get an independent shape
        3) Replace the old shape in geos[0].replace(0, new_shape)
        4) updateMassProperties()

        Args:
            mesh_file:   Path to a .obj/.ply/.stl file.
            scale_range: If not None, a tuple (min, max) from which to sample a uniform scale.
                        If None, uses self.cfg.scale.
        """
        # 1) Build a new Convex (no Geometry)
        fresh_convex = self._build_convex_shape(mesh_file, scale_range)

        # 2) shallowCopy() to avoid “shape already part of another geometry”
        new_shape = fresh_convex.shallowCopy()

        # 3) Swap into the existing Geometry on this body
        geos = self._body.getGeometries()
        if not geos:
            raise RuntimeError(f"MeshObject '{self.cfg.name}' has no geometries to replace.")
        geos[0].replace(0, new_shape)

        # 4) Recompute mass/inertia for the new shape
        self._body.updateMassProperties()

    def randomize_geometry(self, mesh_paths: list[str], scale_range: tuple[float, float] | None = None) -> None:
        """
        Convenience wrapper: pick one filename from mesh_paths uniformly at random,
        then call replace_geometry_from_mesh(...) on it.

        Args:
            mesh_paths:  List of valid mesh_file paths (e.g. ["rock1.obj", "rock2.obj"]).
            scale_range: If not None, a tuple (min, max) from which to sample a uniform scale.
                         If None, uses self.cfg.scale.
        """
        chosen_file = random.choice(mesh_paths)
        self.replace_geometry_from_mesh(chosen_file, scale_range)
