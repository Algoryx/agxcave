from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Tuple

import agx
import agxCollide
import agxIO
import numpy as np

from agxcave.agxenvs.assets.rigid_body import RigidBody
from agxcave.agxenvs.utils.agx_utils import (
    agx_affine_matrix4x4_to_list,
    list_to_agx_affine_matrix4x4,
)
from agxcave.agxenvs.utils.distributions import color_distribution

if TYPE_CHECKING:
    from .log_pile_cfg import WoodLogCfg


class Log(RigidBody):
    """
    Class for tree logs
    """

    cfg: WoodLogCfg

    def __init__(self, cfg: WoodLogCfg, **_):
        cfg.validate()
        self.diameter = cfg.diameter
        self.length = cfg.length
        if cfg.color is None:
            cfg.color = color_distribution(variation=0.5)
        self.color = cfg.color
        super().__init__(cfg)

    @abstractmethod
    def _build_geometry(self) -> agxCollide.Geometry:
        raise NotImplementedError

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

    @classmethod
    def _config_from_properties(cls, properties: dict[str, Any]) -> WoodLogCfg:
        """Decode the configuration owned by this log class."""
        from .log_pile_cfg import WoodLogCfg

        red, green, blue = properties["color"]
        return WoodLogCfg(
            class_type=cls,
            diameter=properties["diameter"],
            length=properties["length"],
            color=(float(red), float(green), float(blue)),
        )

    def set_pose(self, transform: agx.AffineMatrix4x4) -> None:
        """Set the world pose of the existing log body."""
        self.body.setTransform(transform)

    def get_configured_pose(self) -> agx.AffineMatrix4x4 | None:
        """Return the optional fixed pose configured relative to a log pile."""
        if self.cfg.pose is None:
            return None
        rotation, position = self.cfg.pose
        return agx.AffineMatrix4x4(rotation, position)

    def get_endpoints(self) -> Tuple[agx.Vec3, agx.Vec3]:
        """Return positions of log endpoints, in world frame"""
        rb = self.body
        center_position = rb.getPosition()
        # Get rotation quaternion
        rot_quat = rb.getTransform().getRotate()
        # Calculate endpoint positions
        endpoint1 = center_position + rot_quat * agx.Vec3(self.length / 2, 0, 0)
        endpoint2 = center_position + rot_quat * agx.Vec3(-self.length / 2, 0, 0)

        return (endpoint1, endpoint2)


class CylinderLog(Log):
    def __init__(self, cfg: WoodLogCfg, **kwargs):
        super().__init__(cfg, **kwargs)

    def _build_geometry(self) -> agxCollide.Geometry:
        shape = agxCollide.Cylinder(0.5 * self.diameter, self.length)
        return agxCollide.Geometry(shape)


class SquareLog(Log):
    def __init__(self, cfg: WoodLogCfg, **kwargs):
        super().__init__(cfg, **kwargs)

    def _build_geometry(self) -> agxCollide.Geometry:
        # Box uses half-extents. We divide all by 2
        shape = agxCollide.Box(self.diameter / 2, self.length / 2, self.diameter / 2)
        return agxCollide.Geometry(shape)


class MultiSquareLog(Log):
    def get_properties(self) -> dict[str, Any]:
        return {**super().get_properties(), "num_boxes": self.cfg.num_boxes}

    @classmethod
    def _config_from_properties(cls, properties: dict[str, Any]) -> WoodLogCfg:
        cfg = super()._config_from_properties(properties)
        cfg.num_boxes = properties.get("num_boxes")
        return cfg

    def __init__(self, cfg: WoodLogCfg, num_boxes: int = 3, **kwargs):
        if cfg.num_boxes is None:
            cfg.num_boxes = num_boxes
        super().__init__(cfg, **kwargs)

    def _build_geometry(self) -> agxCollide.Geometry:
        # Create a geometry which we can add box-shapes to.
        num_boxes = self.cfg.num_boxes if self.cfg.num_boxes else 3
        geom = agxCollide.Geometry()
        for i in range(num_boxes):
            # Box uses half-extents. We divide all by 2
            shape = agxCollide.Box(self.diameter / 2 / np.sqrt(2), self.length / 2, self.diameter / 2 / np.sqrt(2))
            # Rotate box around its x-axis.
            angle = 0.5 * np.pi / num_boxes * i
            local_transform = agx.AffineMatrix4x4(agx.Quat(angle, agx.Vec3.Y_AXIS()))
            # Add to geometry
            geom.add(shape, local_transform)

        return geom


class CompositeLog(Log):
    """Base for bent, tapered logs assembled from short collision segments."""

    shapes_per_segment: int

    @classmethod
    def _config_from_properties(cls, properties: dict[str, Any]) -> WoodLogCfg:
        cfg = super()._config_from_properties(properties)
        cfg.num_segments = properties["num_segments"]
        cfg.bend_angle_sigma = properties["bend_angle_sigma"]
        cfg.taper_ratio = properties["taper_ratio"]
        cfg.segment_bends = tuple(tuple(pair) for pair in properties["segment_bends"])
        return cfg

    def __init__(self, cfg: WoodLogCfg, **kwargs):
        if cfg.num_segments < 1:
            raise ValueError("Composite logs require num_segments to be at least 1.")
        if cfg.bend_angle_sigma < 0.0:
            raise ValueError("Composite logs require a non-negative bend_angle_sigma.")
        if not 0.0 < cfg.taper_ratio <= 1.0:
            raise ValueError("Composite logs require taper_ratio in the interval (0, 1].")
        if cfg.segment_bends is not None:
            bends = np.asarray(cfg.segment_bends, dtype=float)
            if bends.shape != (cfg.num_segments, 2) or not np.isfinite(bends).all():
                raise ValueError("segment_bends must contain one finite (X, Z) angle pair per segment.")
        super().__init__(cfg, **kwargs)

    def get_properties(self):
        properties = super().get_properties()
        properties.update(
            num_segments=self.cfg.num_segments,
            bend_angle_sigma=self.cfg.bend_angle_sigma,
            taper_ratio=self.cfg.taper_ratio,
            segment_bends=self.cfg.segment_bends,
        )
        return properties

    def _build_geometry(self) -> agxCollide.Geometry:
        geometry = agxCollide.Geometry()
        segment_length = self.length / self.cfg.num_segments
        diameter_powers = np.arange(self.cfg.num_segments + 1) - self.cfg.num_segments / 2
        diameters = self.diameter * self.cfg.taper_ratio**diameter_powers

        endpoint = agx.Vec3(-self.length / 2, 0.0, 0.0)
        orientation = agx.Quat()
        base_endpoint = endpoint
        segment_bends = []
        for index in range(self.cfg.num_segments):
            if self.cfg.segment_bends is None:
                bend_x, bend_z = np.random.normal(0.0, self.cfg.bend_angle_sigma, size=2)
            else:
                bend_x, bend_z = self.cfg.segment_bends[index]
            segment_bends.append((float(bend_x), float(bend_z)))
            bend = agx.Quat(agx.EulerAngles(bend_x, 0.0, bend_z, agx.EulerConvention.XYZs))
            orientation = orientation * bend
            center = endpoint + orientation * agx.Vec3(segment_length / 2, 0.0, 0.0)
            self._add_segment(
                geometry,
                center=center,
                orientation=orientation,
                length=segment_length,
                base_diameter=float(diameters[index]),
                top_diameter=float(diameters[index + 1]),
            )
            endpoint = endpoint + orientation * agx.Vec3(segment_length, 0.0, 0.0)

        self._local_endpoints = (base_endpoint, endpoint)
        self.cfg.segment_bends = tuple(segment_bends)
        return geometry

    @abstractmethod
    def _add_segment(
        self,
        geometry: agxCollide.Geometry,
        *,
        center: agx.Vec3,
        orientation: agx.Quat,
        length: float,
        base_diameter: float,
        top_diameter: float,
    ) -> None:
        raise NotImplementedError

    def get_endpoints(self) -> Tuple[agx.Vec3, agx.Vec3]:
        transform = self.body.getTransform()
        return transform.transformPoint(self._local_endpoints[0]), transform.transformPoint(self._local_endpoints[1])


class HexagonalLog(CompositeLog):
    """Segmented log with a six-sided collision cross-section."""

    shapes_per_segment = 3

    def _add_segment(
        self,
        geometry: agxCollide.Geometry,
        *,
        center: agx.Vec3,
        orientation: agx.Quat,
        length: float,
        base_diameter: float,
        top_diameter: float,
    ) -> None:
        diameter = 0.5 * (base_diameter + top_diameter)
        for index in range(self.shapes_per_segment):
            shape = agxCollide.Box(length / 2, diameter / 4, diameter * np.sqrt(3) / 4)
            cross_section_rotation = agx.Quat(index * np.pi / 3, agx.Vec3.X_AXIS())
            geometry.add(shape, agx.AffineMatrix4x4(cross_section_rotation * orientation, center))


class OctagonalLog(CompositeLog):
    """Segmented log with an eight-sided collision cross-section."""

    shapes_per_segment = 4

    def _add_segment(
        self,
        geometry: agxCollide.Geometry,
        *,
        center: agx.Vec3,
        orientation: agx.Quat,
        length: float,
        base_diameter: float,
        top_diameter: float,
    ) -> None:
        diameter = 0.5 * (base_diameter + top_diameter)
        half_width = diameter / (2 * (1 + np.sqrt(2)))
        for index in range(self.shapes_per_segment):
            shape = agxCollide.Box(length / 2, half_width, diameter / 2)
            cross_section_rotation = agx.Quat(index * np.pi / 4, agx.Vec3.X_AXIS())
            geometry.add(shape, agx.AffineMatrix4x4(cross_section_rotation * orientation, center))


class MultiSkewLog(Log):
    num_boxes = 2

    def get_properties(self) -> dict[str, Any]:
        return {**super().get_properties(), "num_boxes": self.cfg.num_boxes, "skew": self.cfg.skew}

    @classmethod
    def _config_from_properties(cls, properties: dict[str, Any]) -> WoodLogCfg:
        cfg = super()._config_from_properties(properties)
        cfg.num_boxes = properties.get("num_boxes")
        cfg.skew = properties.get("skew", cfg.skew)
        return cfg

    def __init__(
        self,
        cfg: WoodLogCfg | None = None,
        num_boxes=2,
        **kwargs,
    ):
        if cfg is None:
            cfg = kwargs.pop("cfg", None)
        if cfg is None:
            raise TypeError("MultiSkewLog requires cfg as a positional argument or keyword argument.")
        if cfg.num_boxes is None:
            cfg.num_boxes = num_boxes
        self.skew = cfg.skew
        super().__init__(cfg, **kwargs)

    def _build_geometry(self) -> agxCollide.Geometry:
        num_boxes = self.cfg.num_boxes if self.cfg.num_boxes else self.num_boxes
        shape1 = [
            self.length / 2,
            self.skew * self.diameter / 2 / np.sqrt(2),
            self.skew * self.diameter / 2 / np.sqrt(2),
        ]
        shape2 = [self.length / 2, self.diameter / 2 / np.sqrt(2), self.diameter / 2 / np.sqrt(2)]

        shapes = [shape1, shape2]

        # Create a geometry which we can add box-shapes to.
        geom = agxCollide.Geometry()
        for i in range(num_boxes):
            # Box uses half-extents. We divide all by 2
            shape = agxCollide.Box(*shapes[i])
            # Rotate box around its x-axis.
            angle = 0.5 * np.pi / num_boxes * i
            localTransform = agx.AffineMatrix4x4(agx.EulerAngles(angle, 0, 0))
            # Add to geometry
            geom.add(shape, localTransform)

        return geom


class TestLog(Log):
    """Testing some features"""

    @classmethod
    def _config_from_properties(cls, properties: dict[str, Any]) -> WoodLogCfg:
        cfg = super()._config_from_properties(properties)
        # The saved diameter is already sampled; reconstruction must not resample it.
        cfg.sigma = 0.0
        return cfg

    def __init__(
        self,
        cfg: WoodLogCfg | None = None,
        **kwargs,
    ):
        if cfg is None:
            cfg = kwargs.pop("cfg", None)
        if cfg is None:
            raise TypeError("TestLog requires cfg as a positional argument or keyword argument.")
        sigma = cfg.sigma
        cfg.diameter = cfg.diameter * (1 + sigma * 2 * (np.random.rand() - 0.5))
        super().__init__(cfg, **kwargs)

    def _build_geometry(self) -> agxCollide.Geometry:
        shape = agxCollide.Box(self.length / 2, self.diameter / 2, self.diameter / 2)
        return agxCollide.Geometry(shape)


class MeshLog(Log):
    """Testing mesh log"""

    @classmethod
    def _config_from_properties(cls, properties: dict[str, Any]) -> WoodLogCfg:
        cfg = super()._config_from_properties(properties)
        cfg.log_mesh = properties.get("log_mesh")
        cfg.mesh_file = properties.get("mesh_file")
        return cfg

    def __init__(
        self,
        cfg: WoodLogCfg | None = None,
        **kwargs,
    ):
        if cfg is None:
            cfg = kwargs.pop("cfg", None)
        if cfg is None:
            raise TypeError("MeshLog requires cfg as a positional argument or keyword argument.")
        super().__init__(cfg, **kwargs)
        self.log_mesh = self.cfg.log_mesh

    def get_properties(self):
        # Get and update properties from super class
        properties = super(MeshLog, self).get_properties()
        properties["log_mesh"] = self.log_mesh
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
            scaled_vertices.append(agx.Vec3.mul(v, scale))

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
    from .log_pile_cfg import WoodLogCfg

    log_type_int, diameter, length, transform, color, log_mesh = log_info
    log_class = LOG_TYPES_INV[log_type_int]
    cfg = WoodLogCfg(
        class_type=log_class,
        diameter=float(diameter),
        length=float(length),
        color=color.tolist(),
        log_mesh=int(log_mesh),
    )
    log_transform = list_to_agx_affine_matrix4x4(transform.tolist())

    return log_class, cfg, log_transform


def process_log_properties(properties):
    """Reconstruct a log configuration and pose from a versioned file record."""
    from .log_pile_cfg import WoodLogCfg

    cfg = WoodLogCfg.from_properties(properties)
    return cfg.class_type, cfg, list_to_agx_affine_matrix4x4(properties["transform"])
