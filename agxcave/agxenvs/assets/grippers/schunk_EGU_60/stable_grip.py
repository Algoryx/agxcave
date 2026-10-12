"""Standalone EGU 60 asset and analytic, prescribed housing motion."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import agx
import agxSDK
import numpy as np

from agxcave.agxenvs.assets.articulation import Articulation
from agxcave.agxenvs.assets.articulation_cfg import ArticulationCfg
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXArticulationCfg, Physics3DReadMode
from agxcave.agxenvs.control.controllers import ImplicitJointControllerCfg
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs.utils.deallocatable_step_event_listener import DeallocateableStepEventListener

ASSET_DIR = Path(__file__).parent
LOOKAHEAD = np.array([0.0, 0.05, 0.1, 0.2, 0.4])


@configclass
class GripMotionCfg(ConfigBase):
    mode: Literal["static", "vertical", "lateral", "combined"] = "combined"
    frequency_range: tuple[float, float] = (0.5, 2.0)
    acceleration_range: tuple[float, float] = (1.0, 4.0)
    ramp_seconds: float = 2.0
    displacement_limit: float = 0.15
    velocity_limit: float = 0.5
    duration: float = 10.0
    phase: float | None = None

    def __post_init__(self):
        if self.mode not in ("static", "vertical", "lateral", "combined"):
            raise ValueError(f"Unknown grip motion {self.mode!r}")
        for low, high in (self.frequency_range, self.acceleration_range):
            if low <= 0 or high < low:
                raise ValueError("Motion ranges must be positive and ordered.")
        if min(self.ramp_seconds, self.duration, self.displacement_limit, self.velocity_limit) <= 0:
            raise ValueError("Motion duration, ramp, and limits must be positive.")


class GripTrajectory:
    """Position, velocity and acceleration of a quintic-ramped sinusoid, in world axes."""

    def __init__(self, cfg: GripMotionCfg, frequency: float, acceleration: float, phase: float):
        self.cfg = cfg
        self.frequency = float(frequency)
        self.acceleration = float(acceleration)
        self.phase = float(phase)
        self.omega = 2 * np.pi * self.frequency
        self.amplitude = self.acceleration / self.omega**2

    def evaluate(self, time: float):
        t = max(0.0, float(time))
        u = min(t / self.cfg.ramp_seconds, 1.0)
        ramp = 10 * u**3 - 15 * u**4 + 6 * u**5
        dr = (30 * u**2 - 60 * u**3 + 30 * u**4) / self.cfg.ramp_seconds if u < 1 else 0.0
        ddr = (60 * u - 180 * u**2 + 120 * u**3) / self.cfg.ramp_seconds**2 if u < 1 else 0.0
        position, velocity, acceleration = np.zeros(3), np.zeros(3), np.zeros(3)
        axes = {"static": (), "vertical": (2,), "lateral": (0,), "combined": (0, 2)}[self.cfg.mode]
        for axis in axes:
            phase = self.phase + (np.pi / 2 if axis == 0 and self.cfg.mode == "combined" else 0.0)
            sine, cosine = np.sin(self.omega * t + phase), np.cos(self.omega * t + phase)
            position[axis] = self.amplitude * ramp * sine
            velocity[axis] = self.amplitude * (dr * sine + ramp * self.omega * cosine)
            acceleration[axis] = self.amplitude * (
                ddr * sine + 2 * dr * self.omega * cosine - ramp * self.omega**2 * sine
            )
        return position, velocity, acceleration

    def within_limits(self):
        if self.cfg.mode == "static":
            return True
        # |v| <= A sqrt(r_dot^2 + (omega*r)^2). Equality holds for the
        # quadrature combined motion; this is a conservative bound for one axis.
        # Find the ramp's extrema analytically rather than missing peaks on a grid.
        ramp = np.polynomial.Polynomial([0, 0, 0, 10, -15, 6])
        dr = ramp.deriv() / self.cfg.ramp_seconds
        ddr = dr.deriv() / self.cfg.ramp_seconds
        candidates = [0.0, 1.0]
        roots = np.asarray((ddr + self.omega**2 * ramp).roots(), dtype=np.complex128)
        candidates.extend(float(root.real) for root in roots if abs(root.imag) < 1e-10 and 0 < root.real < 1)
        speed_bound = self.amplitude * max(np.hypot(dr(u), self.omega * ramp(u)) for u in candidates)
        return self.amplitude <= self.cfg.displacement_limit and speed_bound <= self.cfg.velocity_limit

    def metadata(self):
        return {
            "mode": self.cfg.mode,
            "frequency_hz": self.frequency,
            "acceleration_amplitude_m_s2": self.acceleration,
            "amplitude_m": self.amplitude,
            "phase_rad": self.phase,
            "ramp_seconds": self.cfg.ramp_seconds,
        }


class HousingMotion(DeallocateableStepEventListener):
    def __init__(self, gripper: StableGripGripper):
        super().__init__(agxSDK.StepEventListener.PRE_COLLIDE)
        self.gripper = gripper

    def preCollide(self, time):
        asset = self.gripper
        if asset.motion_start is None:
            asset.ref_body.setVelocity(agx.Vec3())
        else:
            # Average analytic velocity over the step reproduces the specified
            # position at step boundaries without teleporting the kinematic body.
            elapsed = time - asset.motion_start
            p0 = asset.trajectory.evaluate(elapsed)[0]
            p1 = asset.trajectory.evaluate(elapsed + asset.sim.getTimeStep())[0]
            v = (p1 - p0) / asset.sim.getTimeStep()
            asset.ref_body.setVelocity(agx.Vec3(*v))
        asset.ref_body.setAngularVelocity(agx.Vec3())


class StableGripGripper(Articulation):
    cfg: StableGripGripperCfg

    def _initialize_impl(self):
        super()._initialize_impl()
        self.ref_body.setMotionControl(agx.RigidBody.KINEMATICS)
        self.joint_interface.set_joint_effort_limits(
            {"finger_joint_1": (-self.cfg.actuator_force_limit, self.cfg.actuator_force_limit)}
        )
        self.contact_frames = tuple(self.get_observer_frame(f"finger_{i}.contact_frame") for i in (1, 2))
        self.grasp_frame = self.get_observer_frame("gripper_house.grasp_frame")
        self.fingers = tuple(self.get_rigid_body(f"finger_{i}") for i in (1, 2))
        self.executed_velocity = 0.0
        self.motion_start: float | None = None
        self.motion_ready = False
        self.trajectory = GripTrajectory(self.cfg.motion, 1.0, 1.0, 0.0)
        self._motion_listener = HousingMotion(self)
        self.sim.add(self._motion_listener)

    def reset(self):
        super().reset()
        self.motion_start = None
        self.motion_ready = False
        self.executed_velocity = 0.0
        self.ref_body.setMotionControl(agx.RigidBody.KINEMATICS)

    def sample_motion(self):
        for _ in range(1000):
            phase = np.random.uniform(0, 2 * np.pi) if self.cfg.motion.phase is None else self.cfg.motion.phase
            trajectory = GripTrajectory(
                self.cfg.motion,
                np.random.uniform(*self.cfg.motion.frequency_range),
                np.random.uniform(*self.cfg.motion.acceleration_range),
                phase,
            )
            if trajectory.within_limits():
                self.trajectory = trajectory
                return
            if (
                self.cfg.motion.frequency_range[0] == self.cfg.motion.frequency_range[1]
                and self.cfg.motion.acceleration_range[0] == self.cfg.motion.acceleration_range[1]
                and self.cfg.motion.phase is not None
            ):
                break
        raise ValueError("No feasible grip trajectory after 1000 draws; relax the motion limits or ranges.")

    def set_joint_velocity_target(self, target: dict[str, float]):
        velocity = float(np.clip(target["finger_joint_1"], -self.cfg.jaw_velocity_limit, self.cfg.jaw_velocity_limit))
        if velocity != 0.0:
            self.joint_interface.joints["finger_joint_1"].motor_actuator.setLocked(False)
        self.executed_velocity = -velocity  # positive observation means closing
        if self.motion_ready and self.motion_start is None:
            self.motion_start = float(self.sim.getTimeStamp())
        super().set_joint_velocity_target({"finger_joint_1": velocity})

    def acceleration_reference(self, timestamp: float | None = None):
        timestamp = self.sim.getTimeStamp() if timestamp is None else timestamp
        elapsed = 0.0 if self.motion_start is None else max(0.0, timestamp - self.motion_start)
        return np.stack([self.trajectory.evaluate(elapsed + offset)[2] for offset in LOOKAHEAD])

    def refresh_velocity_hold(self):
        """Capture the current jaw position after a force-limited preparation hold."""
        motor = self.joint_interface.joints["finger_joint_1"].motor_actuator
        motor.setLockedAtZeroSpeed(False)
        motor.setLocked(False)
        motor.setLocked(True)
        motor.setLockedAtZeroSpeed(True)
        motor.setSpeed(0.0)

    def close(self):
        self.sim.remove(self._motion_listener)
        self._motion_listener.close()
        super().close()


@configclass
class StableGripGripperCfg(ArticulationCfg):
    class_type: type = StableGripGripper
    name: str = "gripper"
    reference_body_name: str = "gripper_house"
    joint_names: tuple[str, ...] = ("finger_joint_1", "finger_joint_2")
    plx_cfg: OpenPLXArticulationCfg = OpenPLXArticulationCfg(
        namespace="Schunk_EGU_60",
        model_name="SchunkEGU60StableGrip",
        model_path=ASSET_DIR / "stable_grip.openplx",
        signal_interface_name="signal_interface",
        read_mode=Physics3DReadMode(),
    )
    controllers: dict = {"finger_joint_1": ImplicitJointControllerCfg(locked_at_zero_speed=True)}
    init_state: ArticulationCfg.InitialStateCfg = ArticulationCfg.InitialStateCfg(
        # Rotate the assembly so the fingers hang below the housing. Reflect
        # its origin about the cube height to preserve the prepared grasp location.
        pos=(0, 0, 0.823008),
        rot=(1, 0, 0, 0),
        joint_pos={"finger_joint_1": 0.03095, "finger_joint_2": 0.03095},
        # Bind the coupled drive at this opening to avoid its startup correction.
        rebind=True,
    )
    motion: GripMotionCfg = GripMotionCfg()
    jaw_velocity_limit: float = 0.01
    actuator_force_limit: float = 100.0

    def __post_init__(self):
        if min(self.jaw_velocity_limit, self.actuator_force_limit) <= 0:
            raise ValueError("Gripper velocity and actuator force limits must be positive.")
