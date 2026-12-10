from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any, Tuple

import agx
import agxCollide
import agxIO
import agxRender
import numpy as np

from agxcave.agxenvs.assets.rigid_body import RigidBody
from agxcave.agxenvs.utils.agx_utils import (
    agx_affine_matrix4x4_to_list,
    list_to_agx_affine_matrix4x4,
)
from agxcave.agxenvs.utils.distributions import color_distribution

if TYPE_CHECKING:
    from .wood_log_cfg import (
        CylinderLogCfg,
        MeshLogCfg,
        MultiSkewLogCfg,
        MultiSquareLogCfg,
        SegmentedGeometryCfg,
        SquareLogCfg,
        TestLogCfg,
        WoodLogCfg,
    )


class Log(RigidBody):
    """Rigid log with shared placement, serialization and optional segmented geometry."""

    cfg: WoodLogCfg

    def __init__(self, cfg: WoodLogCfg, *, rng: np.random.Generator | None = None, **_):
        self._rng = rng
        self._visual_segments = []
        cfg.validate()
        self.diameter = cfg.diameter
        self.length = cfg.length
        if cfg.color is None:
            cfg.color = color_distribution(variation=0.5)
        self.color = cfg.color
        super().__init__(cfg)

    def reset(self):
        """Reset log, here means set velocities to 0"""
        body = self.body
        if body is not None:
            body.setVelocity(agx.Vec3(0, 0, 0))
            body.setAngularVelocity(agx.Vec3(0, 0, 0))

    def activate(self):
        self.body.setMotionControl(agx.RigidBody.DYNAMICS)

    def deactivate(self):
        """Deactivate by making kinematic and not-moving"""
        self.body.setMotionControl(agx.RigidBody.KINEMATICS)
        self.body.setVelocity(agx.Vec3(0, 0, 0))
        self.body.setAngularVelocity(agx.Vec3(0, 0, 0))

    def get_properties(self) -> dict[str, Any]:
        """Return geometry, color and world pose for log or config reconstruction."""
        # Construct properties dict
        properties = {
            "log_type_int": LOG_TYPES[type(self)],
            "diameter": self.diameter,
            "length": self.length,
            "transform": agx_affine_matrix4x4_to_list(self.body.getTransform()),
            "color": np.asarray(self.cfg.color).tolist(),
            "material_name": self.cfg.material_name,
            "segmented_geometry": self.cfg.segmented_geometry.to_dict(),
        }

        return properties

    @classmethod
    def from_properties(cls, properties: dict[str, Any]) -> Log:
        """Create the recorded log subclass with its geometry, color and pose.

        Calling this on a concrete subclass requires a matching recorded type.
        The input dictionary is not modified.
        """
        log_class, cfg, transform = process_log_properties(properties)
        if not issubclass(log_class, cls):
            raise ValueError(f"Recorded log type {log_class.__name__} is not a subclass of {cls.__name__}.")
        log = log_class(cfg)
        log.set_pose(transform)
        return log

    def set_pose(self, transform: agx.AffineMatrix4x4) -> None:
        """Set the world pose of the existing log body."""
        self.body.setTransform(transform)

    def get_configured_pose(self) -> agx.AffineMatrix4x4 | None:
        """Return the optional fixed pose configured relative to a log pile."""
        if self.cfg.pose is None:
            return None
        rotation, position = self.cfg.pose
        return agx.AffineMatrix4x4(agx.Quat(*rotation), agx.Vec3(*position))

    def _longitudinal_axis(self) -> agx.Vec3:
        return agx.Vec3.Y_AXIS()

    def _build_geometry(self) -> agxCollide.Geometry:
        geometry = agxCollide.Geometry()
        axis = self._longitudinal_axis()
        segmented_geometry = self.cfg.segmented_geometry
        if segmented_geometry.num_segments < 2:
            self._visual_segments.append((agx.Vec3(), agx.Quat(), self.length, self.diameter))
            self._add_segment(
                geometry, center=agx.Vec3(), orientation=agx.Quat(), length=self.length, diameter=self.diameter
            )
            self._local_endpoints = (axis * (-self.length / 2), axis * (self.length / 2))
            return geometry
        return self._build_segmented_geometry(geometry, axis, segmented_geometry)

    def _build_segmented_geometry(
        self, geometry: agxCollide.Geometry, axis: agx.Vec3, segmented_geometry: SegmentedGeometryCfg
    ) -> agxCollide.Geometry:
        segment_length = self.length / segmented_geometry.num_segments
        powers = np.arange(segmented_geometry.num_segments + 1) - segmented_geometry.num_segments / 2
        diameters = self.diameter * segmented_geometry.taper_ratio**powers
        endpoint = axis * (-self.length / 2)
        base_endpoint = endpoint
        orientation = agx.Quat()
        segment_bends = []
        for index in range(segmented_geometry.num_segments):
            if segmented_geometry.segment_bends is None:
                if self._rng is None:
                    bend_x, bend_z = np.random.normal(0.0, segmented_geometry.bend_angle_sigma, size=2)
                else:
                    bend_x, bend_z = self._rng.normal(0.0, segmented_geometry.bend_angle_sigma, size=2)
            else:
                bend_x, bend_z = segmented_geometry.segment_bends[index]
            segment_bends.append((float(bend_x), float(bend_z)))
            bend = agx.Quat(agx.EulerAngles(bend_x, 0.0, bend_z, agx.EulerConvention.XYZs))
            orientation = orientation * bend
            center = endpoint + orientation * (axis * (segment_length / 2))
            diameter = float((diameters[index] + diameters[index + 1]) / 2)
            self._visual_segments.append((center, orientation, segment_length, diameter))
            self._add_segment(
                geometry,
                center=center,
                orientation=orientation,
                length=segment_length,
                # Taper is stepped: each segment has a constant cross-section.
                diameter=diameter,
            )
            endpoint = endpoint + orientation * (axis * segment_length)
        self._local_endpoints = (base_endpoint, endpoint)
        segmented_geometry.segment_bends = tuple(segment_bends)
        return geometry

    def _add_segment(
        self,
        geometry: agxCollide.Geometry,
        *,
        center: agx.Vec3,
        orientation: agx.Quat,
        length: float,
        diameter: float,
    ) -> None:
        raise NotImplementedError("Log shapes must implement _add_segment or override _build_geometry.")

    def get_endpoints(self) -> Tuple[agx.Vec3, agx.Vec3]:
        transform = self.body.getTransform()
        return transform.transformPoint(self._local_endpoints[0]), transform.transformPoint(self._local_endpoints[1])

    def _create_visual(self) -> None:
        """Render log meshes or the configured collision geometry."""
        if not self.cfg.use_mesh_visual or not self.cfg.visible:
            super()._create_visual()
            return
        segments = self._visual_segments or [(agx.Vec3(), agx.Quat(), self.length, self.diameter)]
        for segment_index, (center, orientation, length, diameter) in enumerate(segments):
            transform = agx.AffineMatrix4x4(orientation, center)
            self._create_bark_visual(
                transform,
                length,
                diameter,
                cap_start=segment_index > 0,
                cap_end=segment_index < len(segments) - 1,
            )
            if segment_index == 0:
                self._create_cut_end_visual(transform, length, diameter, sign=-1)
            if segment_index == len(segments) - 1:
                self._create_cut_end_visual(transform, length, diameter, sign=1)
        if self.cfg.cm_frame_visual:
            agxRender.createAxes(self.body.getFrame(), self.body.getCmFrame().getLocalMatrix(), 1)

    def _create_bark_visual(
        self,
        transform: agx.AffineMatrix4x4,
        length: float,
        diameter: float,
        *,
        cap_start: bool = False,
        cap_end: bool = False,
    ) -> None:
        """Create a segment's bark side and optional internal end caps."""
        visual = agxRender.createMeshVisual(
            _build_cylinder_visual_mesh(length, diameter, cap_start=cap_start, cap_end=cap_end),
            self.body.getFrame(),
            transform,
        )
        agxRender.setRoughness(visual, 0.95)
        agxRender.setMetalness(visual, 0.0)
        texture = self.cfg.texture_file
        if texture:
            agxRender.setBaseColor(visual, agx.Vec4f(1, 1, 1, 1))
            agxRender.setBaseColorTexturePath(visual, texture)
            if self.cfg.normal_texture_file:
                agxRender.setNormalTexturePath(visual, self.cfg.normal_texture_file)
            if self.cfg.surface_texture_file:
                agxRender.setSurfaceTexturePath(visual, self.cfg.surface_texture_file)
            agxRender.setTextureScale(visual, *self.cfg.texture_scale)
        else:
            agxRender.setBaseColor(visual, agx.Vec4f(*self.cfg.color, 1))

    def _create_cut_end_visual(
        self, transform: agx.AffineMatrix4x4, length: float, diameter: float, *, sign: int
    ) -> None:
        """Create a cut face at the negative or positive end of a segment's Y axis."""
        identity = f"{self.cfg.name}:{self.length}:{self.diameter}".encode()
        seed = int.from_bytes(hashlib.blake2b(identity, digest_size=8).digest(), "little")
        visual = agxRender.createMeshVisual(
            _build_cut_end_mesh(length, diameter, sign, seed=seed), self.body.getFrame(), transform
        )
        agxRender.setBaseColor(visual, agx.Vec4f(1, 0.88, 0.70, 1))
        agxRender.setRoughness(visual, 0.95)
        agxRender.setMetalness(visual, 0.0)


class CylinderLog(Log):
    cfg: CylinderLogCfg
    shapes_per_segment = 1

    def _add_segment(
        self,
        geometry: agxCollide.Geometry,
        *,
        center: agx.Vec3,
        orientation: agx.Quat,
        length: float,
        diameter: float,
    ) -> None:
        shape = agxCollide.Cylinder(diameter / 2, length)
        geometry.add(shape, agx.AffineMatrix4x4(orientation, center))


class SquareLog(Log):
    cfg: SquareLogCfg
    shapes_per_segment = 1

    def _add_segment(
        self,
        geometry: agxCollide.Geometry,
        *,
        center: agx.Vec3,
        orientation: agx.Quat,
        length: float,
        diameter: float,
    ) -> None:
        shape = agxCollide.Box(diameter / 2, length / 2, diameter / 2)
        geometry.add(shape, agx.AffineMatrix4x4(orientation, center))


class MultiSquareLog(Log):
    cfg: MultiSquareLogCfg

    def get_properties(self) -> dict[str, Any]:
        return {**super().get_properties(), "num_boxes": self.cfg.num_boxes}

    def _add_segment(
        self,
        geometry: agxCollide.Geometry,
        *,
        center: agx.Vec3,
        orientation: agx.Quat,
        length: float,
        diameter: float,
    ) -> None:
        half_width = diameter / (2 * np.sqrt(2))
        for index in range(self.cfg.num_boxes):
            shape = agxCollide.Box(half_width, length / 2, half_width)
            angle = 0.5 * np.pi / self.cfg.num_boxes * index
            cross_section_rotation = agx.Quat(angle, agx.Vec3.Y_AXIS())
            geometry.add(shape, agx.AffineMatrix4x4(cross_section_rotation * orientation, center))


class HexagonalLog(Log):
    """Log with a six-sided collision cross-section."""

    shapes_per_segment = 3

    def _add_segment(
        self,
        geometry: agxCollide.Geometry,
        *,
        center: agx.Vec3,
        orientation: agx.Quat,
        length: float,
        diameter: float,
    ) -> None:
        for index in range(self.shapes_per_segment):
            shape = agxCollide.Box(diameter / 4, length / 2, diameter * np.sqrt(3) / 4)
            cross_section_rotation = agx.Quat(index * np.pi / 3, agx.Vec3.Y_AXIS())
            geometry.add(shape, agx.AffineMatrix4x4(cross_section_rotation * orientation, center))


class OctagonalLog(Log):
    """Log with an eight-sided collision cross-section."""

    shapes_per_segment = 4

    def _add_segment(
        self,
        geometry: agxCollide.Geometry,
        *,
        center: agx.Vec3,
        orientation: agx.Quat,
        length: float,
        diameter: float,
    ) -> None:
        half_width = diameter / (2 * (1 + np.sqrt(2)))
        for index in range(self.shapes_per_segment):
            shape = agxCollide.Box(half_width, length / 2, diameter / 2)
            cross_section_rotation = agx.Quat(index * np.pi / 4, agx.Vec3.Y_AXIS())
            geometry.add(shape, agx.AffineMatrix4x4(cross_section_rotation * orientation, center))


class MultiSkewLog(Log):
    cfg: MultiSkewLogCfg

    def get_properties(self) -> dict[str, Any]:
        return {**super().get_properties(), "num_boxes": self.cfg.num_boxes, "skew": self.cfg.skew}

    def _add_segment(
        self,
        geometry: agxCollide.Geometry,
        *,
        center: agx.Vec3,
        orientation: agx.Quat,
        length: float,
        diameter: float,
    ) -> None:
        half_width = diameter / (2 * np.sqrt(2))
        for index in range(self.cfg.num_boxes):
            scale = self.cfg.skew if index == 0 else 1.0
            shape = agxCollide.Box(scale * half_width, length / 2, scale * half_width)
            angle = 0.5 * np.pi / self.cfg.num_boxes * index
            cross_section_rotation = agx.Quat(angle, agx.Vec3.Y_AXIS())
            geometry.add(shape, agx.AffineMatrix4x4(cross_section_rotation * orientation, center))


class TestLog(Log):
    """Log with randomized diameter."""

    cfg: TestLogCfg
    shapes_per_segment = 1

    def __init__(self, cfg: TestLogCfg, *, rng: np.random.Generator | None = None, **kwargs):
        if rng is None:
            cfg.diameter *= 1 + cfg.sigma * 2 * (np.random.rand() - 0.5)
        else:
            cfg.diameter *= 1 + cfg.sigma * 2 * (rng.random() - 0.5)
        super().__init__(cfg, rng=rng, **kwargs)

    def _add_segment(
        self,
        geometry: agxCollide.Geometry,
        *,
        center: agx.Vec3,
        orientation: agx.Quat,
        length: float,
        diameter: float,
    ) -> None:
        shape = agxCollide.Box(diameter / 2, length / 2, diameter / 2)
        geometry.add(shape, agx.AffineMatrix4x4(orientation, center))


class MeshLog(Log):
    """Testing mesh log"""

    cfg: MeshLogCfg

    def get_endpoints(self) -> Tuple[agx.Vec3, agx.Vec3]:
        """Return positions of log endpoints, in world frame"""
        rb = self.body
        center_position = rb.getPosition()
        # Get rotation quaternion
        rot_quat = rb.getTransform().getRotate()
        # Calculate endpoint positions
        endpoint1 = center_position + rot_quat * agx.Vec3(0, self.length / 2, 0)
        endpoint2 = center_position + rot_quat * agx.Vec3(0, -self.length / 2, 0)

        return (endpoint1, endpoint2)

    def get_properties(self):
        # Get and update properties from super class
        properties = super(MeshLog, self).get_properties()
        properties["log_mesh"] = self.cfg.log_mesh
        properties["mesh_file"] = self.cfg.mesh_file

        return properties

    def _build_geometry(self) -> agxCollide.Geometry:
        mesh_file = self.cfg.mesh_file
        if mesh_file is None and self.cfg.log_mesh is not None:
            mesh_file = f"agx_env/models/Log/log{self.cfg.log_mesh}.obj"
        if mesh_file is None:
            raise ValueError("MeshLog requires mesh_file or log_mesh to be set.")

        mesh_reader = agxIO.MeshReader()
        mesh_reader.readFile(mesh_file)

        scale = agx.Vec3(self.length, self.diameter, self.diameter)
        scaled_vertices = agx.Vec3Vector()
        for v in mesh_reader.getVertices():
            scaled = agx.Vec3.mul(v, scale)
            # Mesh sources are authored along X; rotate them into the log's Y axis.
            scaled_vertices.append(agx.Vec3(-scaled.y(), scaled.x(), scaled.z()))

        mesh = agxCollide.Trimesh(scaled_vertices, mesh_reader.getIndices(), "Log")
        return agxCollide.Geometry(mesh)


LOGS = {
    "cylinder": CylinderLog,
    "square": SquareLog,
    "test": TestLog,
    "mesh": MeshLog,
    "multisquare": MultiSquareLog,
    "multiskew": MultiSkewLog,
    "hexagonal": HexagonalLog,
    "octagonal": OctagonalLog,
}

# Mapping between log-types and integers
LOG_TYPES = {
    CylinderLog: 0,
    SquareLog: 1,
    TestLog: 2,
    MeshLog: 3,
    MultiSquareLog: 4,
    MultiSkewLog: 5,
    HexagonalLog: 6,
    OctagonalLog: 7,
}
# Inverse map
LOG_TYPES_INV = {v: k for k, v in LOG_TYPES.items()}

pile_info_dtype = np.dtype(
    [
        ("pile_type_int", np.uint64),
        ("terrain_type_int", np.uint64),
        ("num_logs", np.uint64),
        ("grip_position", (np.float32, 3)),
        ("grip_direction", (np.float32, 3)),
    ]
)

log_info_dtype = np.dtype(
    [
        ("log_type_int", np.uint64),
        ("diameter", np.float32),
        ("length", np.float32),
        ("transform", (np.float32, 16)),
        ("color", (np.float64, 3)),
        ("log_mesh", np.uint64),
    ]
)


def process_log_info(log_info):
    """
    Process log_information to log_class and log_kwargs

    Args:
      log_info: list with log information from file

    Returns:
      log_class, log_kwargs
    """
    from .wood_log_cfg import (
        LOG_CFG_TYPES,
        MeshLogCfg,
        TestLogCfg,
    )

    log_type_int, diameter, length, transform, color, log_mesh = log_info
    log_class = LOG_TYPES_INV[log_type_int]
    cfg = LOG_CFG_TYPES[log_class](
        diameter=float(diameter),
        length=float(length),
        color=(float(color[0]), float(color[1]), float(color[2])),
    )
    if isinstance(cfg, MeshLogCfg):
        cfg.log_mesh = int(log_mesh)
    if isinstance(cfg, TestLogCfg):
        cfg.sigma = 0.0
    log_transform = list_to_agx_affine_matrix4x4(transform.tolist())

    return log_class, cfg, log_transform


def process_log_properties(properties):
    """Reconstruct a log configuration and pose from a versioned file record."""
    from .wood_log_cfg import WoodLogCfg

    cfg = WoodLogCfg.from_properties(properties)
    return cfg.class_type, cfg, list_to_agx_affine_matrix4x4(properties["transform"])


def _build_cylinder_visual_mesh(
    length: float, diameter: float, sides: int = 32, *, cap_start: bool = False, cap_end: bool = False
) -> agxRender.MeshData:
    """Build a UV-mapped Y-axis cylinder with optional bark caps at its internal ends."""
    vertices, normals, uvs, indices = agx.Vec3Vector(), agx.Vec3Vector(), agx.Vec2Vector(), agx.UInt32Vector()
    radius = diameter / 2
    for i in range(sides + 1):
        angle = 2 * np.pi * i / sides
        x, z = np.cos(angle), np.sin(angle)
        for y, v in ((-length / 2, 0), (length / 2, 1)):
            vertices.append(agx.Vec3(radius * x, y, radius * z))
            normals.append(agx.Vec3(x, 0, z))
            uvs.append(agx.Vec2(i / sides, v))
        if i < sides:
            for index in (2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2):
                indices.append(index)
    for sign, capped in ((-1, cap_start), (1, cap_end)):
        if not capped:
            continue
        center = len(vertices)
        vertices.append(agx.Vec3(0, sign * length / 2, 0))
        normals.append(agx.Vec3(0, sign, 0))
        uvs.append(agx.Vec2(0.5, 0.5))
        for i in range(sides + 1):
            angle = 2 * np.pi * i / sides
            x, z = np.cos(angle), np.sin(angle)
            vertices.append(agx.Vec3(radius * x, sign * length / 2, radius * z))
            normals.append(agx.Vec3(0, sign, 0))
            uvs.append(agx.Vec2(0.5 + x / 2, 0.5 + z / 2))
            if i < sides:
                triangle = (center, center + i + 1, center + i + 2)
                for index in triangle if sign < 0 else reversed(triangle):
                    indices.append(index)
    mesh = agxRender.MeshData()
    mesh.vertices, mesh.normals, mesh.texCoords, mesh.indices = vertices, normals, uvs, indices
    return mesh


def _build_cut_end_mesh(
    length: float, diameter: float, sign: int, sides: int = 32, rings: int = 14, *, seed: int = 0
) -> agxRender.MeshData:
    """Build warm end grain with an offset pith and irregular growth rings."""
    rng = np.random.default_rng(seed)
    pith_x, pith_z = rng.uniform(-0.12, 0.12, size=2) * diameter / 2
    phases = rng.uniform(0, 2 * np.pi, size=3)
    # Unequal annual growth.
    boundaries = np.concatenate(([0.0], np.cumsum(rng.uniform(0.65, 1.35, size=rings))))
    boundaries = (boundaries / boundaries[-1]) ** 1.3
    contrast = rng.uniform(0.10, 0.18, size=rings)
    warmth = rng.uniform(-0.025, 0.025)
    radial_samples = []
    for ring in range(rings):
        inner, outer = boundaries[ring : ring + 2]
        # Give latewood enough width and contrast to remain visible at pile-view distances.
        for offset, shade in ((0.0, 1.0), (0.55, 1.0), (0.76, 1 - contrast[ring]), (0.97, 1.0)):
            radial_samples.append((inner + (outer - inner) * offset, shade))
    radial_samples.append((1.0, 1.0))

    vertices, normals, colors, indices = agx.Vec3Vector(), agx.Vec3Vector(), agx.Vec4fVector(), agx.UInt32Vector()
    for sample, (fraction, shade) in enumerate(radial_samples):
        radius = diameter / 2 * fraction
        for i in range(sides + 1):
            angle = 2 * np.pi * i / sides
            # Both the offset and waviness vanish at the circular bark seam.
            waviness = 1 + 0.035 * (1 - fraction) * (
                np.sin(3 * angle + phases[0]) + 0.4 * np.sin(7 * angle + phases[1] + fraction * 3)
            )
            vertices.append(
                agx.Vec3(
                    (1 - fraction) * pith_x + radius * waviness * np.cos(angle),
                    sign * length / 2,
                    (1 - fraction) * pith_z + radius * waviness * np.sin(angle),
                )
            )
            normals.append(agx.Vec3(0, sign, 0))
            # A gentle, uneven color transition avoids a pale annulus around every log.
            sapwood = min(1.0, max(0.0, (fraction - 0.62 - 0.04 * np.sin(2 * angle + phases[2])) / 0.38))
            sapwood = sapwood * sapwood * (3 - 2 * sapwood)
            wood_color = (
                0.62 + warmth + 0.04 * sapwood,
                0.41 + warmth * 0.6 + 0.06 * sapwood,
                0.235 + warmth * 0.3 + 0.055 * sapwood,
            )
            colors.append(agx.Vec4f(*(channel * shade for channel in wood_color), 1))
            if sample < len(radial_samples) - 1 and i < sides:
                a = sample * (sides + 1) + i
                b = a + sides + 1
                triangles = (a, b, a + 1, a + 1, b, b + 1)
                for index in triangles if sign < 0 else reversed(triangles):
                    indices.append(index)
    mesh = agxRender.MeshData()
    mesh.vertices, mesh.normals, mesh.colors, mesh.indices = vertices, normals, colors, indices
    return mesh
