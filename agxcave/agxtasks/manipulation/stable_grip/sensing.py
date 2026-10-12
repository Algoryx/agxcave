"""Ideal finger-frame wrench and slip sensing, with physics-rate diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import agx
import agxCollide
import agxSDK
import numpy as np
from agxPythonModules.utils.environment import simulation

from agxcave.agxenvs.sensors.sensor import Sensor
from agxcave.agxenvs.sensors.sensor_cfg import SensorCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.deallocatable_step_event_listener import DeallocateableStepEventListener

if TYPE_CHECKING:
    from agxcave.agxenvs.assets.grippers.schunk_EGU_60.stable_grip import StableGripGripper


def xyz(vector):
    return np.array([vector.x(), vector.y(), vector.z()], dtype=float)


def point_velocity(body: agx.RigidBody, position):
    return xyz(body.getVelocity()) + np.cross(xyz(body.getAngularVelocity()), position - xyz(body.getCmPosition()))


class GripMeasurementListener(DeallocateableStepEventListener):
    def __init__(self, sensor: GripSensor):
        super().__init__(agxSDK.StepEventListener.POST_STEP)
        self.sensor = sensor

    def post(self, time):
        self.sensor.collect()


class GripSensor(Sensor):
    cfg: GripSensorCfg
    gripper: StableGripGripper | None

    def _initialize_impl(self):
        self.sim = simulation()
        prefix = self.cfg.model_name

        def body(name: str) -> agx.RigidBody:
            result = self.sim.getRigidBody(name)
            if result is None:
                raise RuntimeError(f"Grip sensor cannot resolve body {name!r}.")
            return result

        def observer(name: str) -> agx.ObserverFrame:
            result = self.sim.getObserverFrame(name)
            if result is None:
                raise RuntimeError(f"Grip sensor cannot resolve measurement frame {name!r}.")
            return result

        self.fingers = tuple(body(f"{prefix}.finger_{i}") for i in (1, 2))
        self.frames = tuple(observer(f"{prefix}.finger_{i}.contact_frame") for i in (1, 2))
        self.grasp = observer(f"{prefix}.gripper_house.grasp_frame")
        self.cube = body(self.cfg.cube_name)
        self.gripper = None
        self.recording = False
        self.records = []
        self.phase = "unprepared"
        self.reset()
        self._listener = GripMeasurementListener(self)
        self.sim.add(self._listener)

    def reset(self):
        self._cached_time = None
        self._data = None
        self.reference_position = self.relative_position()
        self.accumulated_slip = np.zeros(2)
        self.peak_force = np.zeros(2)
        self.maximum_displacement = 0.0
        self.records = []
        self.phase = "unprepared"
        self.recording = False

    def relative_position(self):
        return xyz(self.grasp.getFrame().transformPointToLocal(self.cube.getPosition()))

    def begin_episode(self):
        self.reference_position = self.relative_position()
        self.accumulated_slip[:] = 0
        self.peak_force[:] = 0
        self.maximum_displacement = 0.0
        self.phase = "ready"
        self._cached_time = None

    @property
    def data(self):
        timestamp = float(self.sim.getTimeStamp())
        if self._cached_time != timestamp or self._data is None:
            self._data = self._measure(timestamp)
            self._cached_time = timestamp
        return self._data

    def _measure(self, timestamp):
        wrench = np.zeros((2, 6))
        slip, angular = np.zeros((2, 2)), np.zeros((2, 3))
        force, depth, valid = np.zeros(2), np.zeros(2), np.zeros(2, dtype=bool)
        normals = np.zeros((2, 3))
        points = []
        frame_origins = []
        for index, (finger, observer) in enumerate(zip(self.fingers, self.frames)):
            frame = observer.getFrame()
            origin = xyz(observer.getPosition())
            frame_origins.append(origin)
            relative_velocity = point_velocity(self.cube, origin) - point_velocity(finger, origin)
            local_velocity = xyz(frame.transformVectorToLocal(agx.Vec3(*relative_velocity)))
            slip[index] = local_velocity[1:]
            relative_angular = self.cube.getAngularVelocity() - finger.getAngularVelocity()
            angular[index] = xyz(frame.transformVectorToLocal(relative_angular))
            contacts = agxCollide.GeometryContactPtrVector()
            self.sim.getSpace().getGeometryContacts(contacts, finger)
            for contact in contacts:
                body0, body1 = (contact.geometry(i).getRigidBody() for i in (0, 1))
                if body0 is None or body1 is None:
                    continue
                if body0.getName() == finger.getName() and body1.getName() == self.cube.getName():
                    sign = 1.0
                elif body1.getName() == finger.getName() and body0.getName() == self.cube.getName():
                    sign = -1.0
                else:
                    continue
                for point in contact.points():
                    if not point.getEnabled():
                        continue
                    normal = sign * xyz(point.getNormalForce())
                    tangential = sign * xyz(point.getTangentialForce())
                    world_force = normal + tangential
                    position = xyz(point.getPoint())
                    world_torque = np.cross(position - origin, world_force)
                    wrench[index, :3] += xyz(frame.transformVectorToLocal(agx.Vec3(*world_force)))
                    wrench[index, 3:] += xyz(frame.transformVectorToLocal(agx.Vec3(*world_torque)))
                    magnitude = point.getNormalForceMagnitude()
                    force[index] += magnitude
                    normals[index] += normal
                    depth[index] = max(depth[index], point.getDepth())
                    valid[index] = True
                    points.append(
                        {
                            "finger": index,
                            "position_world": position.tolist(),
                            "normal_force_world": normal.tolist(),
                            "tangential_force_world": tangential.tolist(),
                            "depth": point.getDepth(),
                        }
                    )
        for i in range(2):
            length = np.linalg.norm(normals[i])
            if length > 0:
                normals[i] /= length
        displacement = self.relative_position() - self.reference_position
        finger_velocity = np.array(
            [
                -np.dot(
                    point_velocity(f, o) - xyz(self.grasp.getVelocity()),
                    xyz(observer.getFrame().transformVectorToWorld(agx.Vec3(1, 0, 0))),
                )
                for f, o, observer in zip(self.fingers, frame_origins, self.frames)
            ]
        )
        aperture = abs(
            np.dot(
                frame_origins[1] - frame_origins[0],
                xyz(self.frames[1].getFrame().transformVectorToWorld(agx.Vec3(1, 0, 0))),
            )
        )
        return {
            "time": timestamp,
            "wrench": wrench,
            "slip": slip,
            "angular_slip": angular,
            "normal_force": force,
            "penetration": depth,
            "contact_valid": valid,
            "force_direction_world": normals,
            "contact_points": points,
            "aperture": aperture,
            "finger_velocity": finger_velocity,
            "displacement": displacement,
            "cube_position_world": xyz(self.cube.getPosition()),
            "cube_rotation_xyzw": np.array([self.cube.getRotation()[i] for i in range(4)]),
        }

    def collect(self):
        # AGX POST_STEP callbacks run before the simulation increments its clock.
        timestamp = float(self.sim.getTimeStamp() + self.sim.getTimeStep())
        sample = self._measure(timestamp)
        self._data = sample
        # Reuse this physics-step measurement in the preparation controller and
        # policy observations instead of querying the same contacts twice.
        self._cached_time = timestamp
        active = self.gripper is not None and self.gripper.motion_start is not None
        if active or self.phase == "force_transition":
            self.accumulated_slip += np.linalg.norm(sample["slip"], axis=1) * self.sim.getTimeStep()
            self.peak_force = np.maximum(self.peak_force, sample["normal_force"])
            self.maximum_displacement = max(self.maximum_displacement, np.linalg.norm(sample["displacement"]))
        if self.recording:
            record = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in sample.items()}
            record["phase"] = "episode" if active else self.phase
            if self.gripper is not None:
                record["executed_velocity"] = self.gripper.executed_velocity
                record["acceleration_reference"] = self.gripper.acceleration_reference(timestamp).tolist()
                record["actuator_effort"] = self.gripper.joint_interface.joints["finger_joint_1"].effort
            self.records.append(record)

    def close(self):
        self.sim.remove(self._listener)
        self._listener.close()
        self.gripper = None


@configclass
class GripSensorCfg(SensorCfg):
    class_type: type = GripSensor
    model_name: str = "Schunk_EGU_60.SchunkEGU60StableGrip"
    cube_name: str = "cube"
