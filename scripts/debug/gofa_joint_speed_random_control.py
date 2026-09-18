"""Measure GoFa joint speeds and efforts while applying random position targets.

The random values are position-control inputs in radians.
"""

from __future__ import annotations

import argparse
import logging
import math
import random
import statistics

import agxSDK
from agxPythonModules.utils.environment import application, init_app, simulation

from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.GoFa.gofa import (
    GOFA_5_SCHUNK_EGPC_FINGER2_CFG,
    GOFA_ARM_JOINTS,
)

logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)


class RandomJointSpeedProbe(agxSDK.StepEventListener):
    """Send random targets and collect the resulting joint velocities."""

    def __init__(
        self,
        robot: Articulation,
        *,
        duration: float,
        command_interval: float,
        control_low: float,
        control_high: float,
        clip: dict[str, tuple[float, float]] | None,
        seed: int,
    ) -> None:
        super().__init__(agxSDK.StepEventListener.POST_STEP)
        simulation().add(self)
        self._robot = robot
        self._joint_names = GOFA_ARM_JOINTS
        self._duration = duration
        self._command_interval = command_interval
        self._control_low = control_low
        self._control_high = control_high
        self._clip = clip
        self._random = random.Random(seed)
        self._start_time: float | None = None
        self._next_command_time = 0.0
        self._samples: dict[str, list[float]] = {name: [] for name in self._joint_names}
        self._effort_samples: dict[str, list[float]] = {name: [] for name in self._joint_names}
        effort_limits = self._robot.joint_interface.joint_effort_limits(self._joint_names)
        self._effort_limit_percent_samples: dict[str, list[float]] = {name: [] for name in self._joint_names}
        self._effort_limit_magnitudes = {
            name: max(abs(lower), abs(upper)) for name, (lower, upper) in effort_limits.items()
        }

    def post(self, time: float) -> None:
        if self._start_time is None:
            self._start_time = time

        elapsed = time - self._start_time
        if elapsed >= self._duration:
            self._print_report()
            simulation().remove(self)
            application().stop()
            return

        if elapsed >= self._next_command_time:
            targets = {name: self._random.uniform(self._control_low, self._control_high) for name in self._joint_names}
            if self._clip is not None:
                targets = {
                    name: min(max(target, self._clip[name][0]), self._clip[name][1]) for name, target in targets.items()
                }
            self._robot.set_joint_position_target(targets)
            self._next_command_time += self._command_interval

        velocities = self._robot.joint_interface.velocities(self._joint_names)
        efforts = self._robot.joint_interface.joint_efforts(self._joint_names)
        for name, velocity in velocities.items():
            self._samples[name].append(abs(velocity))
            self._effort_samples[name].append(abs(efforts[name]))
            self._effort_limit_percent_samples[name].append(
                100.0 * abs(efforts[name]) / self._effort_limit_magnitudes[name]
            )

    def _print_report(self) -> None:
        print("\nGoFa random position-control joint speed report")
        print(f"Control range: ({self._control_low}, {self._control_high}) rad")
        if self._clip is not None:
            print(f"Action clip: {self._clip} rad")
        print(f"Measured duration: {self._duration:.3f} s")
        print(
            "joint                         mean |v|       p95 |v|       max |v|      "
            "mean |v|       p95 |v|       max |v|"
        )
        print(
            "                              [rad/s]       [rad/s]       [rad/s]      [deg/s]       [deg/s]       [deg/s]"
        )
        for name, samples in self._samples.items():
            if not samples:
                print(f"{name:28s} no samples")
                continue
            mean_speed = statistics.fmean(samples)
            p95 = statistics.quantiles(samples, n=20, method="inclusive")[18] if len(samples) > 1 else samples[0]
            max_speed = max(samples)
            rad_to_deg = 180.0 / math.pi
            print(
                f"{name:28s} {mean_speed:12.5f} {p95:13.5f} {max_speed:13.5f}"
                f" {mean_speed * rad_to_deg:13.5f} {p95 * rad_to_deg:13.5f} {max_speed * rad_to_deg:13.5f}"
            )
        print("\nReached absolute joint effort [model units]")
        print("joint                         mean effort    p95 effort    max effort    max limit reached")
        for name, samples in self._effort_samples.items():
            if not samples:
                print(f"{name:28s} no samples")
                continue
            p95 = statistics.quantiles(samples, n=20, method="inclusive")[18] if len(samples) > 1 else samples[0]
            limit_percent = self._effort_limit_percent_samples[name]
            print(
                f"{name:28s} {statistics.fmean(samples):12.5f} {p95:13.5f} {max(samples):12.5f}"
                f" {max(limit_percent):16.2f}%"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=10.0, help="Measurement duration in simulation seconds.")
    parser.add_argument(
        "--command-interval",
        type=float,
        default=0.1,
        help="Time between random position targets in simulation seconds.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducible control inputs.")
    parser.add_argument("--control-low", type=float, default=-50.0)
    parser.add_argument("--control-high", type=float, default=50.0)
    parser.add_argument(
        "--clip",
        action="store_true",
        help="Clip random position targets to the actual per-joint GoFa limits.",
    )
    args = parser.parse_args()
    if args.duration <= 0 or args.command_interval <= 0:
        parser.error("--duration and --command-interval must be positive")
    if args.control_low >= args.control_high:
        parser.error("--control-low must be smaller than --control-high")
    return args


def build_scene() -> None:
    args = parse_args()
    robot = Articulation(GOFA_5_SCHUNK_EGPC_FINGER2_CFG.copy())  # type: ignore
    robot.joint_interface.lock_joints([robot.cfg.joint_names[-1]], True)
    clip = robot.joint_interface.joint_range_limits(GOFA_ARM_JOINTS) if args.clip else None
    RandomJointSpeedProbe(
        robot,
        duration=args.duration,
        command_interval=args.command_interval,
        control_low=args.control_low,
        control_high=args.control_high,
        clip=clip,
        seed=args.seed,
    )
    logger.info("Measuring GoFa joint speeds for %.3f simulation seconds.", args.duration)


if __name__ == "__main__":
    init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)
