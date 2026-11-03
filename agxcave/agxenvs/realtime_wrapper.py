"""Real-time pacing for AGX environments."""

import math
import time
from typing import Any, Dict, Optional

import gymnasium as gym
from agxPythonModules.utils.environment import simulation


class RealtimeWrapper(gym.Wrapper):
    """Synchronize environment stepping to AGX simulation time."""

    def __init__(self, env: gym.Env, *, real_time_factor: float = 1.0):
        if not math.isfinite(real_time_factor) or real_time_factor <= 0:
            raise ValueError("real_time_factor must be finite and greater than zero")
        super().__init__(env)
        self.real_time_factor = real_time_factor
        self._first_step = True
        self._init_wall_clock_time = time.monotonic()
        self._init_simulation_time: float = simulation().getTimeStamp()
        self._dt: float = simulation().getTimeStep()

    def _reset_reference_time(self):
        self._init_wall_clock_time = time.monotonic()
        self._init_simulation_time: float = simulation().getTimeStamp()
        self._dt: float = simulation().getTimeStep()

    def _wait_until(self, target, guard):
        """
        Python time.sleep has a tendency to oversleep, especially on Windows.
        This is noticeable in simulations with timesteps in the ms range.
        """
        while True:
            remaining = target - time.monotonic()
            if remaining <= 0:
                return remaining
            if remaining > guard:
                time.sleep(remaining - guard)
            else:
                break

        # Spin the remainder to avoid sleep overshoot for small timesteps.
        while time.monotonic() < target:
            pass
        return 0.0

    def step(self, action):
        if self._first_step:
            self._first_step = False
            self._reset_reference_time()

        sim_time_before_step: float = simulation().getTimeStamp()

        # Let wall clock time track simulation time in an absolute way. This can lead to jittery stepping
        # with long sleeps on some timesteps and no sleep on others, but avoids accumulating drift.
        target = (
            self._init_wall_clock_time + (sim_time_before_step - self._init_simulation_time) / self.real_time_factor
        )
        # Cap the spin-wait to avoid long busy-waits at low simulation speeds.
        guard = min(self._dt / self.real_time_factor / 4, 0.01)
        _ = self._wait_until(target, guard)

        result = super().step(action)

        # If a wrapped environment renders without stepping the simulation, reset the reference clocks so
        # resuming does not try to catch up by running faster than real time.
        if simulation().getTimeStamp() == sim_time_before_step:
            self._reset_reference_time()

        return result

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        r = super().reset(seed=seed, options=options)
        self._first_step = False
        self._reset_reference_time()
        return r


def optional_realtime_wrapper(env: gym.Env, *, real_time: bool = True, real_time_factor: float = 1.0) -> gym.Env:
    """Optionally synchronize environment stepping to AGX simulation time."""
    if real_time:
        env = RealtimeWrapper(env, real_time_factor=real_time_factor)
    return env
