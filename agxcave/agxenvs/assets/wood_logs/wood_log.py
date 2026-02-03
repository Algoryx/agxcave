from __future__ import annotations

from typing import Tuple, TYPE_CHECKING, Optional
from abc import abstractmethod
import numpy as np

import agx
import agxCollide
import agxIO

from agxcave.agxenvs.utils.agx_utils import (
    agx_affine_matrix4x4_to_list,
    list_to_agx_affine_matrix4x4,
)
from agxcave.agxenvs.utils.distributions import color_distribution
from agxcave.agxenvs.assets.rigid_body import RigidBody

if TYPE_CHECKING:
    from .log_pile_cfg import WoodLogCfg


class Log(RigidBody):
    """
    Class for tree logs
    """

    cfg: WoodLogCfg

    def __init__(self, cfg: WoodLogCfg, **_):
        self.diameter = cfg.diameter
        self.length = cfg.length
        if cfg.color is None:
            cfg.color = color_distribution(variation=0.5)
        self.color = cfg.color
        super().__init__(cfg)
        self.rb = self.body

    @abstractmethod
    def _build_geometry(self) -> agxCollide.Geometry:
        raise NotImplementedError

    def get_rb(self):
        """Return agx.RigidBody object"""
        return self.body

    def reset(self):
        """Reset log, here means set velocities to 0"""
        body = self.get_rb()
        if body is not None:
            body.setVelocity(agx.Vec3(0, 0, 0))
            body.setAngularVelocity(agx.Vec3(0, 0, 0))

    def activate(self):
        self.body.setMotionControl(agx.RigidBody.DYNAMICS)

    def deactivate(self):
        """Deacitvate by making kinematic and not-moving"""
        self.body.setMotionControl(agx.RigidBody.KINEMATICS)
        self.body.setVelocity(agx.Vec3(0, 0, 0))
        self.body.setAngularVelocity(agx.Vec3(0, 0, 0))

    def get_properties(self):
        """Return all log properties (needed to recreate log)"""
        # Construct properties dict
        properties = {
            "log_type_int": LOG_TYPES[type(self)],
            "diameter": self.diameter,
            "length": self.length,
            "transform": agx_affine_matrix4x4_to_list(self.body.getTransform()),
            "color": self.cfg.color,
        }

        return properties

    def set_properties(self, log_info):
        """
        Update log from properties tuple

        Args:
          log_info tuple: (log_type_int, diameter, length, transform)
        """
        transform_raw = log_info["transform"]
        transform_list = transform_raw.tolist() if hasattr(transform_raw, "tolist") else transform_raw
        transform = list_to_agx_affine_matrix4x4(transform_list)
        self.body.setTransform(transform)

    def get_endpoints(self) -> Tuple[agx.Vec3, agx.Vec3]:
        """Return positions of log endpoints, in world frame"""
        rb = self.get_rb()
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
        shape = agxCollide.Cylinder(0.5 * self.diameter, self.length)  # type: ignore
        return agxCollide.Geometry(shape)


class SquareLog(Log):
    def __init__(self, cfg: WoodLogCfg, **kwargs):
        super().__init__(cfg, **kwargs)

    def _build_geometry(self) -> agxCollide.Geometry:
        # Box uses half-extents. We divide all by 2
        shape = agxCollide.Box(self.diameter / 2, self.length / 2, self.diameter / 2)
        return agxCollide.Geometry(shape)


class MultiSquareLog(Log):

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
            shape = agxCollide.Box(
                self.diameter / 2 / np.sqrt(2), self.length / 2, self.diameter / 2 / np.sqrt(2)
            )
            # Rotate box around its x-axis.
            angle = 0.5 * np.pi / num_boxes * i
            local_transform = agx.AffineMatrix4x4(agx.Quat(angle, agx.Vec3.Y_AXIS()))
            # Add to geometry
            geom.add(shape, local_transform)

        return geom


class MultiSkewLog(Log):
    num_boxes = 2

    def __init__(
        self,
        cfg: Optional[WoodLogCfg] = None,
        num_boxes=2,
        **kwargs,
    ):
        if cfg is None:
            cfg = kwargs.pop("cfg", None)
        if cfg is None:
            raise TypeError("MultiSkewLog requires cfg as a positional argument or keyword argument.")
        if cfg.num_boxes is None:
            cfg.num_boxes = num_boxes
        super().__init__(cfg, **kwargs)
        self.skew = self.cfg.skew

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

    def __init__(
        self,
        cfg: Optional[WoodLogCfg] = None,
        **kwargs,
    ):
        if cfg is None:
            cfg = kwargs.pop("cfg", None)
        if cfg is None:
            raise TypeError("TestLog requires cfg as a positional argument or keyword argument.")
        sigma = cfg.sigma
        cfg.diameter = cfg.diameter * (1 + sigma * 2 * (np.random.rand() - 0.5))
        super().__init__(cfg, **kwargs)
        # Add random part to diameter
        self.diameter = self.diameter * (1 + self.cfg.sigma * 2 * (np.random.rand() - 0.5))

    def _build_geometry(self) -> agxCollide.Geometry:
        shape = agxCollide.Box(self.length / 2, self.diameter / 2, self.diameter / 2)
        return agxCollide.Geometry(shape)


class MeshLog(Log):
    """Testing mesh log"""

    def __init__(
        self,
        cfg: Optional[WoodLogCfg] = None,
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

        return properties

    def _build_geometry(self) -> agxCollide.Geometry:
        mesh_file = self.cfg.mesh_file
        if mesh_file is None and self.cfg.log_mesh is not None:
            mesh_file = f"agx_env/models/Log/log{self.cfg.log_mesh}.obj"
        if mesh_file is None:
            raise ValueError("MeshLog requires mesh_file or log_mesh to be set.")

        mesh_reader = agxIO.MeshReader()
        mesh_reader.readFile(mesh_file)  # type: ignore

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
}

# Mapping between log-types and integers
LOG_TYPES = {
    CylinderLog: 0,
    SquareLog: 1,
    TestLog: 2,
    MeshLog: 3,
    MultiSquareLog: 4,
    MultiSkewLog: 5,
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
