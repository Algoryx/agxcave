import numpy as np

import agxSDK
import agxPowerLine

from agxPythonModules.utils.environment import simulation

import openplx


class EngineControl(agxSDK.StepEventListener):
    """
    Class for controlling the engine force range. This is to simulate the variable torque available
    at different engine RPM. The torque is decided using a lookup table and a PID controller.
    """

    def __init__(self, signals, imu):
        self._closed = False
        super().__init__(agxSDK.StepEventListener.PRE_STEP)

        self.signals = signals
        self.imu = imu

        self.target_speed = 0

        torque_table_rpms = [
            0,
            10,
            100,
            200,
            300,
            400,
            500,
            600,
            700,
            800,
            900,
            1000,
            1100,
            1200,
            1300,
            1400,
            1500,
            1750,
            2000,
            2500,
            3000,
            3500,
            4500,
            17000,
        ]
        self.torque_table = agxPowerLine.LinearLookupTable(None)
        for rpm in torque_table_rpms:
            tau = self.parametric_torque(rpm, tau0=5000, omega1=2000, tau1=5500, alpha=0.0003)

            self.torque_table.insertValue(rpm, tau)

        # Set up a PI controller to adjust torque range dynamically
        self.interval_size = 10
        k_p_alpha = 0.25
        k_i = 100
        max_speed = 2.2
        self.pid = PID(k_p_alpha, k_i, max_speed, self.torque_table, self.signals)

    def pre(self, time):
        if self._closed:
            return
        # get torque range center point from PI-controller
        torque_c, torque_curve_max = self.pid.get_torque_range_midpoint(
            self.target_speed, self.imu.get_local_velocity()[0]
        )

        # calculate torque range endpoints
        torque_min = torque_c - self.interval_size
        torque_max = torque_c + self.interval_size

        # clip values to avoid negatives or exceeding torque curve range
        torque_min = max(0, torque_min)
        torque_max = min(torque_curve_max, torque_max)

        # update torque range
        self.set_engine_torque_range(torque_min, torque_max)

    def set_target_speed(self, target_speed):
        """
        Set target speed for vehicle
        """
        self.target_speed = target_speed

    def set_engine_torque_range(self, torque_min, torque_max):
        """
        Set available torque range for engine
        """
        torque_range = openplx.Math.Vec2.from_xy(torque_min, torque_max)
        self.signals.send("engine_torque_range_input", torque_range)

    def close(self) -> None:
        if self._closed:
            return

        self._closed = True
        del self.signals
        del self.imu
        del self.pid
        del self.torque_table

    def parametric_torque(self, rpm, tau0=1500, omega1=600, tau1=2000, alpha=1e-4, **kwargs):
        """
        Parametric curve to define engine's torque curve

        The curve is defined piecewise.
        First phase is a quadratic
        Second phase is exponential

        tau0 - max torque at 0 rpm
        tau1 - global max torque
        omega1 - rpm at which maximum occurs
        alpha - exponential decay factor
        """

        # Masks for each phase (to vectorize)
        mask_a = rpm < 2 * omega1
        mask_b = 1 - mask_a

        # First segment is quaratic between (0, tau0) -- (2*omega1, tau0)
        torque_a = (tau0 - tau1) / omega1**2 * (rpm**2 - 2 * omega1 * rpm) + tau0
        torque_b = tau0 * np.exp(-alpha * (rpm - 2 * omega1))

        return mask_a * torque_a + mask_b * torque_b


class PID:
    """
    We measure speed but can only set torque. And we can't set
    the torque directly, only set a range of available values.
    Hence, we need to use a custom PID (currently PI)
    """

    def __init__(self, k_p_alpha, k_i, max_speed, torque_table, signals):
        self.table = torque_table
        self.dt = simulation().getTimeStep()
        self.vmax = max_speed

        # Init the P and I terms
        self.integral = 0
        self.wind_up_limit = 3.5

        self.alpha = k_p_alpha
        self.k_i = k_i

        self.signals = signals

    def compute_error(self, target_speed, current_speed):
        """
        Differce between vehicle target speed and actual speed
        """
        err = target_speed - current_speed
        if target_speed < 0 or (current_speed < 0 and target_speed == 0):
            err = -err
        return err

    def get_torque_range_midpoint(self, target_speed, current_speed):
        """
        Calculate the torque range midpoint using PI control
        """

        # Get current upper limit from torque curve
        engine_torque = self.signals.get_output("engine_torque")
        if engine_torque is None:
            engine_torque = 0

        tau_max = self.table.lookup(engine_torque)

        # Update P-coefficient
        k_p = self.alpha * tau_max * self.vmax

        # Update P and I terms
        err = self.compute_error(target_speed, current_speed)

        # Compute torque interval center point
        tau_c = k_p * err + self.k_i * self.integral

        self.integral += err * self.dt
        self.integral = min(self.integral, self.wind_up_limit)

        return tau_c, tau_max
