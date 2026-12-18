"""Real-time pacing for AGX environments."""

import math
import time
from collections import deque
from typing import TYPE_CHECKING, Any, Dict, Optional, cast

import gymnasium as gym
from agxPythonModules.agxRender.environment import simulation

if TYPE_CHECKING:
    from agxcave.agxenvs import ManagerBasedEnv


class RealtimeWrapper(gym.Wrapper):
    """Synchronize environment stepping to AGX simulation time on a best-effort basis.

    Simulation cost and operating-system scheduling may delay steps beyond their target time.
    """

    def __init__(self, env: gym.Env, *, real_time_factor: float = 1.0):
        if not math.isfinite(real_time_factor) or real_time_factor <= 0:
            raise ValueError("real_time_factor must be finite and greater than zero")
        super().__init__(env)
        self.real_time_factor = real_time_factor
        self._first_step = True
        self._init_wall_clock_time = time.perf_counter()
        self._base_env = cast("ManagerBasedEnv", env.unwrapped)
        self._render_enabled = self._base_env.cfg.sim.render_interval > 0
        self._render_period = 1 / 60
        self._next_render_time = self._init_wall_clock_time + self._render_period
        self._init_simulation_time: float = simulation().getTimeStamp()
        self._dt: float = simulation().getTimeStep()
        self._sleep_overshoots: deque[float] = deque(maxlen=128)

    def _reset_reference_time(self):
        self._init_wall_clock_time = time.perf_counter()
        self._next_render_time = self._init_wall_clock_time + self._render_period
        self._init_simulation_time: float = simulation().getTimeStamp()
        self._dt: float = simulation().getTimeStep()

    def _wait_until(self, target: float, guard: float) -> float:
        """Wait until a wall-clock deadline, rendering frames when enabled.

        Python time.sleep has a tendency to oversleep, especially on Windows.
        This is noticeable in simulations with timesteps in the ms range.
        """
        remaining = target - time.perf_counter()
        if remaining <= 0:
            return remaining
        while remaining > guard:
            duration = remaining - guard
            if self._render_enabled:
                now = target - remaining
                if now >= self._next_render_time:
                    # Pace render starts; a render that exceeds the period needs no extra wait.
                    self._next_render_time = now + self._render_period
                    self._base_env._sim_ctx.render(viewer=self._base_env.viewer)
                    now = time.perf_counter()
                    remaining = target - now
                    continue
                duration = min(duration, self._next_render_time - now)
            start = time.perf_counter()
            time.sleep(duration)
            now = time.perf_counter()
            self._sleep_overshoots.append(max(0.0, now - start - duration))
            if not self._render_enabled:
                break
            remaining = target - now

        # Spin the remainder to avoid sleep overshoot for small timesteps.
        while time.perf_counter() < target:
            pass
        return 0.0

    def _spin_guard(self) -> float:
        # Use a recent high percentile to allow for typical sleep overshoot, with
        # a limit on CPU use for large timesteps and fast simulation speeds.
        if self._sleep_overshoots:
            samples = sorted(self._sleep_overshoots)
            estimate = samples[math.ceil(0.95 * len(samples)) - 1]
        else:
            estimate = 0.001
        return min(max(estimate, 0.0001), 0.01, self._dt / self.real_time_factor / 4)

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
        _ = self._wait_until(target, self._spin_guard())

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
