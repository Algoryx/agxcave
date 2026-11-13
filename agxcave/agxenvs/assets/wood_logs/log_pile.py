from __future__ import annotations

import json
import operator
import sys
from typing import Iterator, Sequence, TYPE_CHECKING, cast
import random
import struct
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Iterator, Sequence, cast

import agx
import agxSDK
import agxRender

from agxPythonModules.agxRender.environment import create_or_set_script_context, simulation

import numpy as np
import numpy.typing as npt


from agxcave.agxenvs.assets.rigid_body_collection import RigidBodyCollection
from agxcave.agxenvs.assets.wood_logs.wood_log import (
    Log,
    log_info_dtype,
    pile_info_dtype,
    process_log_info,
    process_log_properties,
)

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.rigid_body_cfg import RigidBodyCfg
    from agxcave.agxenvs.assets.wood_logs.log_pile_cfg import LogPileCfg


_PILE_FILE_MAGIC = b"AGXCPILE"
_PILE_FILE_VERSION = 2


class LogPile(RigidBodyCollection):
    """Collection with the log-specific pile behavior used by the forwarder tasks."""

    cfg: LogPileCfg
    logs: list[Log]
    logs_dict: dict[str, Log] | None
    yaw: float
    position: npt.NDArray[np.float64]
    sim: agxSDK.Simulation

    def __init__(self, cfg: LogPileCfg):
        self.sim = simulation()
        cfg.validate()
        self._rng = np.random.default_rng(cfg.seed)
        self._py_rng = random.Random(cfg.seed)
        super().__init__(cfg.copy())

    def _create_asset(self, cfg: RigidBodyCfg):
        """Construct logs with the pile's local random generator."""
        from .wood_log_cfg import WoodLogCfg

        if not isinstance(cfg, WoodLogCfg):
            raise TypeError("LogPile child assets must use WoodLogCfg.")
        if not isinstance(cfg.class_type, type) or not issubclass(cfg.class_type, Log):
            raise TypeError("LogPile child configs must construct Log subclasses.")
        return cfg.class_type(cfg, rng=self._rng)

    def _initialize_impl(self):
        self.cfg.validate()
        self.logs_dict = None
        self.assembly = None

        self.sigma_pos = self.cfg.sigma_pos
        self.sigma_rot = self.cfg.sigma_rot

        self.set_position(self.cfg.position)
        self.set_yaw(self.cfg.yaw)

        self._explicit_logs = bool(self.cfg.rigid_bodies)
        if self._explicit_logs:
            super()._initialize_impl()
        else:
            # The base collection needs the generated log configs in rigid_bodies.
            # Supply them temporarily, then restore the template config so it can
            # be reused to generate a different number or size of logs.
            template_cfg = self.cfg
            self.cfg = template_cfg.replace(rigid_bodies=self._build_log_cfgs())
            try:
                super()._initialize_impl()
            finally:
                self.cfg = template_cfg

        self.logs = [cast(Log, asset) for asset in self.assets.values()]
        self.reset()

    def _capture_initial_log_properties(self) -> None:
        self._initial_log_properties = deepcopy([log.get_properties() for log in self])

    @property
    def initial_log_properties(self) -> list[dict[str, Any]]:
        """Independent copy of log geometry, colors and world poses after reset."""
        return deepcopy(self._initial_log_properties)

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
        return cls._from_records([process_log_properties(log.get_properties()) for log in log_list])

    @classmethod
    def _from_records(cls, records):
        """Restore saved world poses as fixed poses in a pile at the world origin."""
        from .log_pile_cfg import LogPileCfg

        log_cfgs = {}
        for i, (_, source_cfg, transform) in enumerate(records):
            cfg = source_cfg.copy()
            position = transform.getTranslate()
            rotation = transform.getRotate()
            cfg.pose = (
                tuple(rotation),
                tuple(position),
            )
            cfg.name = f"Log_{i:05d}"
            log_cfgs[cfg.name] = cfg

        pile_obj = cls(cfg=LogPileCfg(rigid_bodies=log_cfgs, position=(0.0, 0.0, 0.0), yaw=0.0))
        for i, (_, _, transform) in enumerate(records):
            log = cast(Log, pile_obj.assets[f"Log_{i:05d}"])
            log.set_pose(transform)
        pile_obj._capture_initial_log_properties()
        return pile_obj

    def _build_log_cfgs(self) -> dict[str, RigidBodyCfg]:
        cfgs: dict[str, RigidBodyCfg] = {}
        x, y, z = self.position
        dz = 0.0
        assert self.cfg.wood_log_cfg is not None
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
        _, log_class_and_kwargs_list = load_pile_info(filename)

        if not log_class_and_kwargs_list:
            raise ValueError("No logs found in file.")
        return cls._from_records(log_class_and_kwargs_list)

    def _create_visual(self):
        # Visuals are created by each rigid body asset.
        pass

    def save(self, filename, info_dict=None):
        """
        Save a versioned pile file, including sampled segmented-log bends.

        New files use version 2 with nested segmented-log settings. ``load_pile_info``
        and ``from_file`` also accept the original fixed-record binary format.

        Args:
          filename: (str) filename (path) to save to
          info_dict: dict with additional information to save to header
            can be used to store e.g. 'grip_position', and 'grip_direction'
        """
        # Version 2: magic, little-endian uint32 version, then a UTF-8 JSON
        # payload. Variable-length bend arrays are stored without float32 loss.
        header = np.zeros((1,), dtype=pile_info_dtype)
        header["pile_type_int"] = PILE_TYPES[type(self)]
        header["terrain_type_int"] = 0
        for name, value in (info_dict or {}).items():
            header[name] = value
        header["num_logs"] = len(self)
        field_names = cast(tuple[str, ...], pile_info_dtype.names)
        payload = {
            "header": {name: header[name][0].tolist() for name in field_names},
            "logs": [log.get_properties() for log in self],
        }
        encoded = json.dumps(payload, allow_nan=False).encode("utf-8")
        with open(filename, "wb") as f:
            f.write(_PILE_FILE_MAGIC)
            f.write(struct.pack("<I", _PILE_FILE_VERSION))
            f.write(encoded)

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

    def rotate(self, yaw: float = 0.0):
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
        self.set_yaw(self.yaw + yaw)

    def reset(self):
        """Reapply fixed pile-relative poses and resample the remaining logs."""
        # Take current position and yaw
        x, y, z = self.position
        yaw = self.yaw
        # Use dz as a 'counter' for stacking logs on each other
        dz = 0
        # Preserve explicit mapping order; only generated placements are shuffled.
        if not self._explicit_logs:
            self._py_rng.shuffle(self.logs)
        generated_logs = []
        pile_rotation = agx.Quat(yaw, agx.Vec3.Z_AXIS())
        for log in self:
            log.reset()
            local_pose = log.get_configured_pose()
            if local_pose is None:
                generated_logs.append(log)
            else:
                position = agx.Vec3(x, y, z) + pile_rotation * local_pose.getTranslate()
                rotation = local_pose.getRotate() * pile_rotation
                log.set_pose(agx.AffineMatrix4x4(rotation, position))
        if self._explicit_logs:
            self._py_rng.shuffle(generated_logs)
        for log in generated_logs:
            # Add half-diameter
            dz += log.diameter / 2
            # Generate random x- and y- displacements
            dx, dy = self._rng.uniform(-self.sigma_pos, self.sigma_pos, size=2)
            # Set position
            log.body.setPosition(agx.Vec3(x + dx, y + dy, z + dz))
            # Set rotation
            random_deviation = self._rng.uniform(-self.sigma_rot, self.sigma_rot)
            log.body.setRotation(agx.EulerAngles(yaw + random_deviation, 0, 0, agx.EulerConvention.ZYXr))
            # Add second diameter of log to counter, to prepare for next layer
            dz += log.diameter / 2
        self._capture_initial_log_properties()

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
    LogPile: 2,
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
    """Read versioned pile files or the original fixed-record binary format."""
    with open(filename, "rb") as f:
        if f.read(len(_PILE_FILE_MAGIC)) == _PILE_FILE_MAGIC:
            version_bytes = f.read(4)
            if len(version_bytes) != 4:
                raise ValueError("Truncated log pile file version.")
            version = struct.unpack("<I", version_bytes)[0]
            if version != _PILE_FILE_VERSION:
                raise ValueError(f"Unsupported log pile file version: {version}.")
            payload = json.load(f)
            file_header = payload["header"]
            if file_header["num_logs"] != len(payload["logs"]):
                raise ValueError("Log pile header count does not match its records.")
            pile_info = {
                "pile_type_int": file_header["pile_type_int"],
                "pile_type": PILE_TYPES_INV[file_header["pile_type_int"]],
                "terrain_type_int": file_header["terrain_type_int"],
                "grip_position": np.asarray(file_header["grip_position"], dtype=np.float32),
                "grip_direction": np.asarray(file_header["grip_direction"], dtype=np.float32),
            }
            return pile_info, [process_log_properties(record) for record in payload["logs"]]

        f.seek(0)
        # Open header, and read number of logs
        header: npt.NDArray[np.void] = np.fromfile(f, pile_info_dtype, count=1)
        if len(header) != 1:
            raise ValueError("Truncated legacy log pile header.")
        pile_type_int = header["pile_type_int"][0]
        terrain_type_int = header["terrain_type_int"][0]
        num_logs = header["num_logs"][0]
        grip_position = header["grip_position"][0]
        grip_direction = header["grip_direction"][0]

        log_info = np.fromfile(f, count=num_logs, dtype=log_info_dtype)
        if len(log_info) != num_logs:
            raise ValueError("Truncated legacy log pile records.")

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
