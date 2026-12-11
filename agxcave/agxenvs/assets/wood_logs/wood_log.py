from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Tuple

import agx
import agxCollide
import agxIO
import agxRender
import agxUtil
import numpy as np

from agxcave.agxenvs.assets.rigid_body import RigidBody
from agxcave.agxenvs.utils.agx_utils import (
    agx_affine_matrix4x4_to_list,
    list_to_agx_affine_matrix4x4,
)
from agxcave.agxenvs.utils.distributions import color_distribution
from agxcave.config_path_utils import serialize_config_path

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
        """Return full configuration, sampled geometry and the current world pose.

        The configuration records initial velocities, not current body velocities.
        """
        texture_paths = {
            "texture_file": serialize_config_path(self.cfg.texture_file) if self.cfg.texture_file is not None else None,
            "normal_texture_file": (
                serialize_config_path(self.cfg.normal_texture_file)
                if self.cfg.normal_texture_file is not None
                else None
            ),
            "surface_texture_file": (
                serialize_config_path(self.cfg.surface_texture_file)
                if self.cfg.surface_texture_file is not None
                else None
            ),
            "cut_end_texture_file_1": (
                serialize_config_path(self.cfg.cut_end_texture_file_1)
                if self.cfg.cut_end_texture_file_1 is not None
                else None
            ),
            "cut_end_texture_file_2": (
                serialize_config_path(self.cfg.cut_end_texture_file_2)
                if self.cfg.cut_end_texture_file_2 is not None
                else None
            ),
        }
        properties = {
            "config": _json_safe_config_value(self.cfg.to_dict() | texture_paths),
            "log_type_int": LOG_TYPES[type(self)],
            "diameter": self.diameter,
            "length": self.length,
            "transform": agx_affine_matrix4x4_to_list(self.body.getTransform()),
            "color": np.asarray(self.cfg.color).tolist(),
            **texture_paths,
            "texture_scale": list(self.cfg.texture_scale),
            "use_mesh_visual": self.cfg.use_mesh_visual,
            "material_name": self.cfg.material_name,
            "segmented_geometry": self.cfg.segmented_geometry.to_dict(),
        }

        return properties

    @classmethod
    def from_properties(cls, properties: dict[str, Any]) -> Log:
        """Create the recorded log subclass with its geometry, appearance and pose.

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
            self._visual_segments.append((agx.Vec3(), agx.Quat(), self.length, self.diameter, self.diameter))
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
            self._visual_segments.append(
                (center, orientation, segment_length, float(diameters[index]), float(diameters[index + 1]))
            )
            self._add_segment(
                geometry,
                center=center,
                orientation=orientation,
                length=segment_length,
                # Collision shapes retain a constant cross-section per segment.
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
        if not self.cfg.use_mesh_visual or not self.cfg.visible or not self._visual_segments:
            super()._create_visual()
            return
        segments = self._visual_segments
        for segment_index, (center, orientation, length, start_diameter, end_diameter) in enumerate(segments):
            transform = agx.AffineMatrix4x4(orientation, center)
            self._create_bark_visual(
                transform,
                length,
                start_diameter,
                end_diameter,
                cap_start=segment_index > 0,
                cap_end=segment_index < len(segments) - 1,
            )
            if segment_index == 0:
                self._create_cut_end_visual(transform, length, start_diameter, sign=-1)
            if segment_index == len(segments) - 1:
                self._create_cut_end_visual(transform, length, end_diameter, sign=1)
        if self.cfg.cm_frame_visual:
            agxRender.createAxes(self.body.getFrame(), self.body.getCmFrame().getLocalMatrix(), 1)

    def _create_bark_visual(
        self,
        transform: agx.AffineMatrix4x4,
        length: float,
        diameter: float,
        end_diameter: float,
        *,
        cap_start: bool = False,
        cap_end: bool = False,
    ) -> None:
        """Create a tapered bark segment and optional internal end caps."""
        visual = agxRender.createMeshVisual(
            _build_visual_mesh(length, diameter, end_diameter=end_diameter, cap_start=cap_start, cap_end=cap_end),
            self.body.getFrame(),
            transform,
        )
        agxRender.setRoughness(visual, 0.95)
        agxRender.setMetalness(visual, 0.0)
        texture = self.cfg.texture_file
        if texture:
            agxRender.setBaseColor(visual, agx.Vec4f(1, 1, 1, 1))
            agxRender.setBaseColorTexturePath(visual, str(texture))
            if self.cfg.normal_texture_file:
                agxRender.setNormalTexturePath(visual, str(self.cfg.normal_texture_file))
            if self.cfg.surface_texture_file:
                agxRender.setSurfaceTexturePath(visual, str(self.cfg.surface_texture_file))
            agxRender.setTextureScale(visual, *self.cfg.texture_scale)
        else:
            agxRender.setBaseColor(visual, agx.Vec4f(*self.cfg.color, 1))

    def _create_cut_end_visual(
        self, transform: agx.AffineMatrix4x4, length: float, diameter: float, *, sign: int
    ) -> None:
        """Create a cut face at the negative or positive end of a segment's Y axis."""
        visual = agxRender.createMeshVisual(
            _build_visual_mesh(length, diameter, cap_start=sign < 0, cap_end=sign > 0, include_side=False),
            self.body.getFrame(),
            transform,
        )
        texture = self.cfg.cut_end_texture_file_1 if sign < 0 else self.cfg.cut_end_texture_file_2
        if texture is not None:
            identity = f"{self.cfg.name}:{self.length}:{self.diameter}".encode()
            seed = int.from_bytes(hashlib.blake2b(identity, digest_size=8).digest(), "little")
            agxRender.setBaseColor(visual, agx.Vec4f(1, 1, 1, 1))
            agxRender.setBaseColorTexturePath(visual, str(texture))
            agxRender.setTextureRotation(visual, (seed % 4) * np.pi / 2)
        else:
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


def _json_safe_config_value(value):
    """Convert config paths and NumPy values without dropping config fields."""
    if isinstance(value, Path):
        return serialize_config_path(value)
    if isinstance(value, (np.ndarray, np.generic)):
        return _json_safe_config_value(value.tolist())
    if isinstance(value, dict):
        return {key: _json_safe_config_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_config_value(item) for item in value]
    return value


def process_log_properties(properties):
    """Reconstruct a log configuration and pose from a versioned file record."""
    from .wood_log_cfg import WoodLogCfg

    cfg = WoodLogCfg.from_properties(properties)
    return cfg.class_type, cfg, list_to_agx_affine_matrix4x4(properties["transform"])


def _build_visual_mesh(
    length: float,
    diameter: float,
    sides: int = 32,
    *,
    end_diameter: float | None = None,
    cap_start: bool = False,
    cap_end: bool = False,
    include_side: bool = True,
) -> agxRender.MeshData:
    """Taper AGX's cylinder mesh and select side and cap faces without overlapping end surfaces."""
    if end_diameter is None:
        end_diameter = diameter
    radius_slope = (diameter - end_diameter) / (2 * length)
    data = agxUtil.PrimitiveMeshGenerator.createCylinderRenderData(diameter / 2, length, sides)
    mesh = agxRender.MeshData()
    face_normals = {0.0} if include_side else set()
    if cap_start:
        face_normals.add(-1.0)
    if cap_end:
        face_normals.add(1.0)
    vertex_indices = {}
    for index, (vertex, normal, uv) in enumerate(
        zip(data.getVertexArray(), data.getNormalArray(), data.getTexCoordArray())
    ):
        if normal.y() not in face_normals:
            continue
        is_side = normal.y() == 0
        fraction = vertex.y() / length + 0.5
        scale = 1 + (end_diameter / diameter - 1) * fraction
        vertex = agx.Vec3(vertex.x() * scale, vertex.y(), vertex.z() * scale)
        if is_side:
            normal = agx.Vec3(normal.x(), radius_slope, normal.z())
            normal.normalize()
        vertex_indices[index] = len(mesh.vertices)
        mesh.vertices.append(vertex)
        mesh.normals.append(normal)
        # Preserve the bark's existing longitudinal texture direction.
        mesh.texCoords.append(agx.Vec2(uv.x(), 1 - uv.y()) if is_side else uv)
    indices = data.getIndexArray()
    for offset in range(0, len(indices), 3):
        triangle = (indices[offset], indices[offset + 1], indices[offset + 2])
        if all(index in vertex_indices for index in triangle):
            for index in triangle:
                mesh.indices.append(vertex_indices[index])
    return mesh
