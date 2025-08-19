from __future__ import annotations

from typing import Tuple, TYPE_CHECKING
from abc import ABC, abstractmethod
import numpy as np

import agx
import agxOSG
import agxCollide

from agxcave.agxenvs.utils.agx_utils import (
    agx_affine_matrix4x4_to_list,
    list_to_agx_affine_matrix4x4,
)
from agxcave.agxenvs.utils.distributions import color_distribution

if TYPE_CHECKING:
    from .log_pile_cfg import WoodLogCfg


class Log(ABC):
    """
    Class for tree logs
    """

    cfg: WoodLogCfg
    rb: agx.RigidBody
    visual: agxOSG.GeometryNode | None

    def __init__(self, cfg, **_):
        self.visual = None
        self.cfg = cfg
        self.diameter = cfg.diameter
        self.length = cfg.length
        self.color = cfg.color

    @abstractmethod
    def create_rb(self):
        raise NotImplementedError

    def get_rb(self):
        """Return agx.RigidBody object"""
        return self.rb

    def reset(self):
        """Reset log, here means set velocities to 0"""
        rb = self.get_rb()
        if rb is not None:
            rb.setVelocity(agx.Vec3(0, 0, 0))
            rb.setAngularVelocity(agx.Vec3(0, 0, 0))

    def activate(self):
        self.rb.setMotionControl(agx.RigidBody.DYNAMICS)

    def deactivate(self):
        """Deacitvate by making kinematic and not-moving"""
        self.rb.setMotionControl(agx.RigidBody.KINEMATICS)
        self.rb.setVelocity(agx.Vec3(0, 0, 0))
        self.rb.setAngularVelocity(agx.Vec3(0, 0, 0))

    def get_properties(self):
        """Return all log properties (needed to recreate log)"""
        # Construct properties dict
        properties = {
            "log_type_int": LOG_TYPES[type(self)],
            "diameter": self.diameter,
            "length": self.length,
            "transform": agx_affine_matrix4x4_to_list(self.rb.getTransform()),
            "color": self.color,
        }

        return properties

    def set_properties(self, log_info):
        """
        Update log from properties tuple

        Args:
          log_info tuple: (log_type_int, diameter, length, transform)
        """

        transform = list_to_agx_affine_matrix4x4(log_info["transform"].tolist())
        self.rb.setTransform(transform)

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

    def __init__(
        self,
        cfg: WoodLogCfg,
        **kwargs,
    ):
        super().__init__(cfg, **kwargs)
        # self.density = density  # how use?
        self.transform = None
        self.rb = self.create_rb()

    def create_rb(self) -> agx.RigidBody:
        # Create agx.RigidBody
        rb = agx.RigidBody(
            agxCollide.Geometry(
                agxCollide.Cylinder(0.5 * self.diameter, self.length)  # type: ignore
            )
        )

        # set transform, color etc if given
        if self.transform is not None:
            rb.setTransform(self.transform)
        if self.color is None:
            self.color = color_distribution(variation=0.5)

        return rb


class SquareLog(Log):
    def __init__(self, diameter=0.1, length=3.5, transform=None, density=0.8, color=None, **kwargs):
        super(SquareLog, self).__init__(**kwargs)
        self.diameter = diameter
        self.length = length
        # self.density = density  # how use?
        self.color = color
        self.transform = transform

    def create_rb(self):
        # Create agx.RigidBody
        # Box uses half-extents. We divide all by 2
        rb = agx.RigidBody(
            agxCollide.Geometry(
                agxCollide.Box(self.length / 2, self.diameter / 2, self.diameter / 2)
            )
        )
        self.rb = rb

        if self.transform is not None:
            self.rb.setTransform(self.transform)
        if self.color is not None:
            self.color = self.color
        else:
            self.color = color_distribution(variation=0.5)

        return rb


class MultiSquareLog(Log):
    num_boxes = 2

    def __init__(
        self,
        num_boxes=2,  # Number of boxes in the log.
        diameter=0.1,
        length=3.5,
        transform=None,
        color=None,
        **kwargs,
    ):
        super(MultiSquareLog, self).__init__(**kwargs)
        self.diameter = diameter
        self.length = length
        self.color = color
        self.transform = transform

    def create_rb(self):
        # Create a geometry which we can add box-shapes to.
        geom = agxCollide.Geometry()
        for i in range(self.num_boxes):
            # Box uses half-extents. We divide all by 2
            shape = agxCollide.Box(
                self.length / 2, self.diameter / 2 / np.sqrt(2), self.diameter / 2 / np.sqrt(2)
            )
            # Rotate box around its x-axis.
            angle = 0.5 * np.pi / self.num_boxes * i
            localTransform = agx.AffineMatrix4x4(agx.EulerAngles(angle, 0, 0))
            # Add to geometry
            geom.add(shape, localTransform)

        # Create agx.RigidBody
        self.rb = agx.RigidBody(geom)

        if self.transform is not None:
            self.rb.setTransform(self.transform)
        if self.color is not None:
            self.color = self.color
        else:
            self.color = color_distribution(variation=0.5)

        return self.rb


class MultiSkewLog(Log):
    num_boxes = 2

    def __init__(
        self,
        num_boxes=2,  # Number of boxes in the log.
        diameter=0.1,
        length=3.5,
        skew=1.1,
        transform=None,
        color=None,
        **kwargs,
    ):
        super(MultiSkewLog, self).__init__(**kwargs)
        self.diameter = diameter
        self.length = length
        self.color = None
        self.skew = skew

        shape1 = [
            self.length / 2,
            self.skew * self.diameter / 2 / np.sqrt(2),
            self.skew * self.diameter / 2 / np.sqrt(2),
        ]
        shape2 = [self.length / 2, self.diameter / 2 / np.sqrt(2), self.diameter / 2 / np.sqrt(2)]

        shapes = [shape1, shape2]

        # Create a geometry which we can add box-shapes to.
        geom = agxCollide.Geometry()
        for i in range(self.num_boxes):
            # Box uses half-extents. We divide all by 2
            shape = agxCollide.Box(*shapes[i])
            # Rotate box around its x-axis.
            angle = 0.5 * np.pi / self.num_boxes * i
            localTransform = agx.AffineMatrix4x4(agx.EulerAngles(angle, 0, 0))
            # Add to geometry
            geom.add(shape, localTransform)

        # Create agx.RigidBody
        self.rb = agx.RigidBody(geom)

        if transform is not None:
            self.rb.setTransform(transform)
        if color is not None:
            self.color = color
        else:
            self.color = color_distribution(variation=0.5)


class TestLog(Log):
    """Testing some features"""

    def __init__(
        self, diameter=0.1, length=3.5, density=0.8, sigma=0.5, transform=None, color=None, **kwargs
    ):
        super(TestLog, self).__init__(**kwargs)
        self.length = length
        # self.density = density  # how use?
        self.sigma = sigma
        # Add random part to diameter
        self.diameter = diameter * (1 + self.sigma * 2 * (np.random.rand() - 0.5))

        # Create agx.RigidBody
        rb = agx.RigidBody(
            agxCollide.Geometry(
                agxCollide.Box(self.length / 2, self.diameter / 2, self.diameter / 2)
            )
        )
        self.rb = rb

        if transform is not None:
            self.rb.setTransform(transform)
        if color is not None:
            self.color = color
        else:
            self.color = color_distribution(variation=0.5)


class MeshLog(Log):
    """Testing mesh log"""

    def __init__(
        self,
        diameter=0.1,
        length=3.5,
        density=0.8,
        sigma=0.5,
        log_mesh=1,
        transform=None,
        color=None,
        **kwargs,
    ):
        super(MeshLog, self).__init__(**kwargs)
        self.length = length
        self.diameter = diameter
        self.log_mesh = log_mesh

        # Load mesh
        import agxIO

        mesh_reader = agxIO.MeshReader()
        log_file = "agx_env/models/Log/log{}.obj".format(log_mesh)
        mesh_reader.readFile(log_file)  # type: ignore

        def scale_mesh(vertices: agx.Vec3Vector, scale: agx.Vec3):
            scaled = agx.Vec3Vector()
            for v in vertices:
                scaled.append(agx.Vec3.mul(v, scale))
            return scaled

        # Scale mesh, create rb
        scale = agx.Vec3(length, diameter, diameter)
        scaled_vertices = scale_mesh(mesh_reader.getVertices(), scale)  # type: ignore
        mesh = agxCollide.Trimesh(scaled_vertices, mesh_reader.getIndices(), "Log")
        log_geometry = agxCollide.Geometry(mesh)
        rb = agx.RigidBody(log_geometry)
        self.rb = rb

        if transform is not None:
            self.rb.setTransform(transform)
        if color is not None:
            self.color = color
        else:
            self.color = color_distribution(variation=0.5)

    def get_properties(self):
        # Get and update properties from super class
        properties = super(MeshLog, self).get_properties()
        properties["log_mesh"] = self.log_mesh

        return properties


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
    log_type_int, diameter, length, transform, color, log_mesh = log_info
    log_class = LOG_TYPES_INV[log_type_int]
    log_kwargs = {
        "diameter": float(diameter),
        "length": float(length),
        "transform": list_to_agx_affine_matrix4x4(transform.tolist()),
        "color": color,
        "log_mesh": log_mesh,
    }

    return log_class, log_kwargs
