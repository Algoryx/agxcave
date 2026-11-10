"""Compare pacing guards with a headless AGX environment.

Example: python scripts/debug/benchmark_realtime_guard.py --output guards.json
Use --pin-cpu --load on Linux to add contention on the benchmark's CPU.
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
import types
from collections import deque
from collections.abc import Sequence
from typing import cast

import gymnasium as gym
from agxPythonModules.utils.environment import simulation

import agxcave.agxtasks  # noqa: F401
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.realtime_wrapper import RealtimeWrapper
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

CASES = {
    "fixed": None,
    "adaptive_100us_10ms_128": (0.0001, 0.01, 128),
    "adaptive_500us_10ms_128": (0.0005, 0.01, 128),
    "adaptive_100us_5ms_32": (0.0001, 0.005, 32),
}


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        raise ValueError("Cannot calculate a percentile without samples")
    sorted_values = sorted(values)
    return sorted_values[math.ceil(fraction * len(values)) - 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--load", action="store_true")
    parser.add_argument("--factors", nargs="+", type=float, choices=[0.1, 1.0, 5.0], default=[0.1, 1.0, 5.0])
    parser.add_argument("--pin-cpu", action="store_true")
    args = parser.parse_args()
    if args.pin_cpu:
        if not hasattr(os, "sched_setaffinity"):
            parser.error("--pin-cpu requires OS CPU affinity support")
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})  # pyright: ignore - runtime check prevents this call
    worker = None
    if args.load:
        worker = subprocess.Popen([sys.executable, "-c", "while True: pass"])
    task = "agxcave/Rock-Capturing-v0"
    base = None
    results = []
    try:
        cfg = parse_env_cfg(task, device="cpu", headless=True, render_interval=0)
        base = gym.make(task, cfg=cfg)
        cases = [(factor, name, repeat) for factor in args.factors for name in CASES for repeat in range(args.repeats)]
        random.Random(813).shuffle(cases)
        for factor, name, repeat in cases:
            parameters = CASES[name]
            history = deque(maxlen=parameters[2] if parameters else 1)
            lateness, guards, overshoots = [], [], []
            arrivals_late = [0]
            record = [False]
            wrapper = RealtimeWrapper(base, real_time_factor=factor)

            def measured_wait(self, target, unused_guard):
                remaining = target - time.perf_counter()
                guard = 0.0
                if remaining <= 0:
                    if record[0]:
                        arrivals_late[0] += 1
                else:
                    interval = self._dt / factor
                    if parameters is None:
                        guard = min(self._dt / 4, interval / 4, 0.01)
                    else:
                        floor, ceiling, _ = parameters
                        estimate = percentile(history, 0.95) if history else 0.001
                        guard = min(max(estimate, floor), ceiling, interval / 4)
                    duration = remaining - guard
                    if duration > 0:
                        started = time.perf_counter()
                        time.sleep(duration)
                        if parameters is not None:
                            overshoot = max(0.0, time.perf_counter() - started - duration)
                            history.append(overshoot)
                            if record[0]:
                                overshoots.append(overshoot)
                    while time.perf_counter() < target:
                        pass
                if record[0]:
                    lateness.append(max(0.0, time.perf_counter() - target))
                    guards.append(guard)
                return 0.0

            wrapper._wait_until = types.MethodType(measured_wait, wrapper)
            wrapper.reset(seed=42)
            base.action_space.seed(42)
            count = {0.1: 90, 1.0: 300, 5.0: 1000}[factor]
            start_cpu = time.process_time()
            start_wall = time.perf_counter()
            exclude_next = True
            for i in range(count):
                record[0] = not exclude_next
                _, _, terminated, truncated, _ = wrapper.step(base.action_space.sample())
                exclude_next = False
                if terminated or truncated:
                    wrapper.reset(seed=42)
                    # Ignore the first step after each reference reset.
                    exclude_next = True
            elapsed = time.perf_counter() - start_wall
            cpu = time.process_time() - start_cpu
            result = {
                "factor": factor,
                "strategy": name,
                "repeat": repeat + 1,
                "load": args.load,
                "samples": len(lateness),
                "cpu_percent": 100 * cpu / elapsed,
                "elapsed_s": elapsed,
                "median_ms": percentile(lateness, 0.5) * 1000,
                "p95_ms": percentile(lateness, 0.95) * 1000,
                "p99_ms": percentile(lateness, 0.99) * 1000,
                "max_ms": max(lateness) * 1000,
                "late_arrival_percent": 100 * arrivals_late[0] / len(lateness),
                "guard_p50_ms": percentile(guards, 0.5) * 1000,
                "guard_p95_ms": percentile(guards, 0.95) * 1000,
                "overshoot_p95_ms": percentile(overshoots, 0.95) * 1000 if overshoots else None,
                "sleep_samples": len(overshoots),
                "guard_samples_ms": [value * 1000 for value in guards],
                "overshoot_samples_ms": [value * 1000 for value in overshoots],
                "sim_dt": simulation().getTimeStep(),
                "env_step_dt": cast(ManagerBasedEnv, base.unwrapped).step_dt,
            }
            results.append(result)
            with open(args.output, "w") as file:
                json.dump(results, file, indent=2)
            summary = {key: value for key, value in result.items() if not key.endswith("_samples_ms")}
            print("RESULT", json.dumps(summary), flush=True)
    finally:
        if base is not None:
            base.close()
        if worker:
            worker.terminate()
            worker.wait()


if __name__ == "__main__":
    main()
