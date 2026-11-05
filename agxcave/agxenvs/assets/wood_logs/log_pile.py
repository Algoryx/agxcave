from __future__ import annotations

import operator
import sys
from typing import Iterator, Sequence, TYPE_CHECKING, cast
import random

import numpy as np
import numpy.typing as npt
import agx
import agxSDK
import agxRender

from agxPythonModules.agxRender.environment import create_or_set_script_context, simulation

from agxcave.agxenvs.assets.rigid_body_collection import RigidBodyCollection
from agxcave.agxenvs.assets.wood_logs.wood_log import log_info_dtype, pile_info_dtype, process_log_info
from agxcave.agxenvs.assets.wood_logs.wood_log import Log

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.rigid_body_cfg import RigidBodyCfg
    from agxcave.agxenvs.assets.wood_logs.log_pile_cfg import LogPileCfg


class LogPile(RigidBodyCollection):
    """Collection with the log-specific pile behaviour used by the forwarder tasks."""

    cfg: LogPileCfg
    logs: list[Log]
    logs_dict: dict[str, Log] | None
    yaw: float
    position: npt.NDArray[np.float64]
    sim: agxSDK.Simulation
    _log_material: agx.Material

    def __init__(self, cfg: LogPileCfg):
        self.sim = simulation()
        super().__init__(cfg)

    def _initialize_impl(self):
        self.logs_dict = None
        self.assembly = None

        self.sigma_pos = self.cfg.sigma_pos
        self.sigma_rot = self.cfg.sigma_rot

        self.set_position(self.cfg.position)
        self.set_yaw(self.cfg.yaw)

        self.cfg.rigid_bodies = self._build_log_cfgs()
        super()._initialize_impl()

        self.logs = [cast(Log, asset) for asset in self.assets.values()]
        self._log_material = agx.Material(self.cfg.wood_log_cfg.material_name)
        self.apply_material(self._log_material)
        self.reset()

    def __iter__(self) -> Iterator[Log]:
        return iter(self.logs)

    def __len__(self):
        return len(self.logs)

    def __getitem__(self, key):
        if isinstance(key, slice):
            cls = type(self)
            return cls.from_list(self.logs[key])
        index = operator.index(key)
        return self.logs[index]

    def __setitem__(self, position, log):
        self.logs[position] = log

    def get_name_to_log_dict(self):
        # Construct log_dict if not already done
        if self.logs_dict is None:
            self.logs_dict = {}
            for log in self:
                self.logs_dict[log.body.getName()] = log

        return self.logs_dict

    @classmethod
    def from_list(cls, log_list):
        """Return a LogPile from a list of logs (spawns new logs with same properties)."""
        if not log_list:
            raise ValueError("from_list requires at least one log.")

        from .log_pile_cfg import LogPileCfg

        base_cfg = log_list[0].cfg.copy()
        pile_cfg = LogPileCfg(
            wood_log_cfg=base_cfg,
            num_logs=len(log_list),
        )
        pile_cfg.rigid_bodies = {}
        for i, log in enumerate(log_list):
            cfg = log.cfg.copy()
            cfg.name = f"Log_{i:05d}"
            pile_cfg.rigid_bodies[cfg.name] = cfg

        pile_obj = cls(pile_cfg)
        for log, src in zip(pile_obj.logs, log_list):
            log.set_properties(src.get_properties())
        return pile_obj

    def _build_log_cfgs(self) -> dict[str, RigidBodyCfg]:
        cfgs: dict[str, RigidBodyCfg] = {}
        x, y, z = self.position
        dz = 0.0
        for i in range(self.cfg.num_logs):
            log_cfg = self.cfg.wood_log_cfg.copy()
            log_cfg.name = f"Log_{i:05d}"
            dz += log_cfg.diameter / 2
            log_cfg.init_state.pos = (x, y, z + dz)
            log_cfg.init_state.rot = (1.0, 0.0, 0.0, 0.0)
            dz += log_cfg.diameter / 2
            cfgs[log_cfg.name] = log_cfg
        return cfgs

    @classmethod
    def from_file(cls, filename):
        """Return a Pile, from a file with saved pile information"""
        # Load pile info, as a dict and a list of (class, kwargs) tuples
        pile_info_dict, log_class_and_kwargs_list = load_pile_info(filename)

        from .log_pile_cfg import LogPileCfg

        if not log_class_and_kwargs_list:
            raise ValueError("No logs found in file.")

        first_cfg = log_class_and_kwargs_list[0][1].copy()
        pile_cfg = LogPileCfg(
            wood_log_cfg=first_cfg,
            num_logs=len(log_class_and_kwargs_list),
        )
        pile_cfg.rigid_bodies = {}
        for i, (_, log_cfg, _) in enumerate(log_class_and_kwargs_list):
            cfg = log_cfg.copy()
            cfg.name = f"Log_{i:05d}"
            pile_cfg.rigid_bodies[cfg.name] = cfg

        pile_obj = cls(pile_cfg)
        for log, (_, _, transform) in zip(pile_obj.logs, log_class_and_kwargs_list):
            log.body.setTransform(transform)

        return pile_obj

    def _create_visual(self):
        # Visuals are created by each rigid body asset.
        pass

    def save(self, filename, info_dict={}):
        """
        Save pile to file

        Args:
          filename: (str) filename (path) to save to
          info_dict: dict with additional information to save to header
            can be used to store e.g. 'grip_position', and 'grip_direction'
        """
        # Write header, with number of logs and grip pose
        with open(filename, "wb") as f:
            f.seek(0, 0)
            header = np.zeros((1,), dtype=pile_info_dtype)
            header["pile_type_int"] = PILE_TYPES[type(self)]
            header["terrain_type_int"] = 0  # not used for now
            header["num_logs"] = len(self)

            # Write some extra information to the header
            # (not 100% sure I can do this dynamically)
            for name, value in info_dict.items():
                header[name] = value
            # header['grip_position'] = grip_pose[0]
            # header['grip_direction'] = grip_pose[1]

            header.tofile(f)
            f.close()

        # Write log data
        with open(filename, "ab") as f:
            f.seek(0, 2)  # seek end of file
            data = np.zeros((1,), dtype=log_info_dtype)
            for log in self:
                # Get log properties
                properties = log.get_properties()
                # Take log properties from dict to array
                for key, value in properties.items():
                    data[key] = value
                f.write(data.tobytes())
            f.close()

    def activate(self):
        """Make all logs dynamic"""
        for log in self:
            log.activate()

    def deactivate(self):
        """Make all logs static"""
        for log in self:
            log.deactivate()

    def add_log(self, log):
        """Add log"""
        self.logs.append(log)

    def remove_log(self, log):
        """Remove log"""
        self.logs.remove(log)

    def transfer_log(self, log, other_pile):
        """Transfer log to other pile"""
        self.remove_log(log)
        other_pile.add_log(log)

    def apply_material(self, material):
        for log in self:
            for geom in log.body.getGeometries():
                geom.setMaterial(material)

    def get_material(self, name: str) -> agx.Material:
        if name != self._log_material.getName():
            raise KeyError(name)
        return self._log_material

    def set_position(self, position: Sequence[float] | npt.NDArray[np.float64]):
        # Make sure position is 3-vector...
        self.position = np.array(position).astype(np.float64)

    def set_yaw(self, yaw: float):
        self.yaw = yaw

    def set_pose(self, position=None, yaw=None):
        if position is not None:
            self.set_position(position)
        if yaw is not None:
            self.set_yaw(yaw)

    def translate(self, delta_position=[0, 0, 0]):
        """Add delta_position to all logs in pile"""
        # Update pile general position
        self.set_position(np.add(self.position, delta_position))
        # Update position of every log rigidbody
        for log in self:
            log.body.setPosition(log.body.getPosition() + agx.Vec3(*delta_position))

    def rotate(self, yaw=0):
        # Construct rotation matrix
        rotation_matrix = agx.Quat(agx.EulerAngles(0, 0, yaw, agx.EulerConvention.XYZs))

        # Set pivot point, to rotate around
        pivot_point = agx.Vec3(*self.position)

        for log in self:
            # Rotate the log positions
            initial_position = log.body.getPosition()
            new_position = rotation_matrix * (initial_position - pivot_point) + pivot_point
            log.body.setPosition(new_position)

            # Rotate the log angles
            initial_rot = log.body.getRotation()
            new_rot = initial_rot * rotation_matrix
            log.body.setRotation(new_rot)

    def reset(self):
        # Take current position and yaw
        x, y, z = self.position
        yaw = self.yaw
        # Use dz as a 'counter' for stacking logs on each other
        dz = 0
        # Shuffle log order
        random.shuffle(self.logs)
        for log in self:
            log.reset()
            # Add half-diameter
            dz += log.diameter / 2
            # Generate random x- and y- displacements
            dx, dy = 2 * (np.random.rand(2) - 0.5) * self.sigma_pos
            # Set position
            log.body.setPosition(agx.Vec3(x + dx, y + dy, z + dz))
            # Set rotation
            random_deviation = 2 * (np.random.rand() - 0.5) * self.sigma_rot
            log.body.setRotation(agx.EulerAngles(yaw + random_deviation, 0, 0, agx.EulerConvention.ZYXr))
            # Add second diameter of log to counter, to prepare for next layer
            dz += log.diameter / 2

    def get_mean_speed(self):
        """Return mean speed of all logs"""
        speeds = []
        for log in self:
            velocity = log.body.getVelocity()
            speeds.append(velocity.length())
        return np.mean(speeds)


class SingleLogPile(LogPile):
    """Pile containing a single log."""

    def __init__(self, **kwargs):
        # Run parent init
        super().__init__(**kwargs)
        self.num_logs = 1


class MultiLogPile(LogPile):
    """Test pile of multiple logs.

    Args:
      num_logs: (int) Number of logs,
      sigma_pos: (float) position variation,
      (in terms of max_diameter)
      sigma_rot: (float) rotation variation,
    """

    def __init__(self, num_logs=10, sigma_pos=0.5, sigma_rot=0.25, **kwargs):
        # Run parent init
        super().__init__(**kwargs)

        self.num_logs = num_logs
        self.logs = []
        self.sigma_pos = sigma_pos
        self.sigma_rot = sigma_rot


PILES = {
    "single": SingleLogPile,
    "multi": MultiLogPile,
}

# Mapping between log-types and integers
PILE_TYPES = {
    SingleLogPile: 0,
    MultiLogPile: 1,
}

# Compatibility aliases for the previous public log-pile names. These remain
# namespaced under ``wood_logs`` and therefore do not conflict with the generic
# ``agxcave.agxenvs.assets.Pile``.
Pile = LogPile
SinglePile = SingleLogPile
MultiPile = MultiLogPile

# Inverse map
PILE_TYPES_INV = {v: k for k, v in PILE_TYPES.items()}


def load_pile_info(filename):
    # Open filen get header and load log-information
    with open(filename, "rb") as f:
        # Open header, and read number of logs
        header: npt.NDArray[np.void] = np.fromfile(f, pile_info_dtype, count=1)
        pile_type_int = header["pile_type_int"][0]
        terrain_type_int = header["terrain_type_int"][0]
        num_logs = header["num_logs"][0]
        grip_position = header["grip_position"][0]
        grip_direction = header["grip_direction"][0]

        log_info = np.fromfile(f, count=num_logs, dtype=log_info_dtype)

    pile_info_dict = {
        "pile_type_int": pile_type_int,
        "pile_type": PILE_TYPES_INV[pile_type_int],
        "terrain_type_int": terrain_type_int,
        "grip_position": grip_position,
        "grip_direction": grip_direction,
    }

    # Loop log_info
    log_class_and_kwargs_list = []
    for i in range(num_logs):
        log_class, log_cfg, log_transform = process_log_info(log_info[i])
        log_class_and_kwargs_list.append((log_class, log_cfg, log_transform))

    return pile_info_dict, log_class_and_kwargs_list


def build_scene():
    # pylint: disable=import-outside-toplevel

    from agxcave.agxenvs.assets.wood_logs.wood_log import SquareLog
    from agxcave.agxenvs.assets.wood_logs.log_pile_cfg import LogPileCfg, WoodLogCfg

    from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
    from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG

    # Read and set up forwarder from OpenPLX-file
    vehicle = Forwarder895(KOMATSU_FORWARDER_CFG)
    vehicle.reset()

    # Read and set up pile of logs
    pile_cfg = LogPileCfg(num_logs=5, wood_log_cfg=WoodLogCfg(class_type=SquareLog, diameter=0.4, length=5.5))
    log_pile = LogPile(pile_cfg)
    log_pile.reset()

    # Fix near and far plane of camera to remove some flickering
    camera_data = agxRender.getCameraData()
    camera_data.nearClippingPlane = 0.1
    camera_data.farClippingPlane = 5000
    agxRender.applyCameraData(camera_data)

    agxRender.setBackgroundColor(agx.Vec4f(0.53, 0.81, 0.98, 1.0))


if __name__ == "__main__":
    # pylint: disable=import-outside-toplevel

    sim = agxSDK.Simulation()
    create_or_set_script_context(sim)
    build_scene()
    app = agxRender.Application()
    if not app.parseArgumentList(sys.argv):
        raise RuntimeError("agxRender.Application.parseArgumentList failed")
    app.options().simulation = sim
    if not app.run():
        raise RuntimeError("agxRender.Application.run failed")
