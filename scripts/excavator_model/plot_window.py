from __future__ import annotations

from typing import Callable

import agxPlot
from agxPythonModules.utils.environment import simulation


class PlotWindow:
    """Manage AGX plot windows and optional web plotting."""

    def __init__(self) -> None:
        # Local plot windows are created on demand in add_line().
        self._plot = simulation().getPlotSystem()
        self._time_data = simulation().getTimeDataSeries()
        self._windows: dict[str, agxPlot.PlotWindow] = {}
        self._plot.add(agxPlot.WebPlot(True))

    def add_line(self, window: str, key: str, value_fn: Callable[[], float]) -> None:
        plot_window = self._windows.get(window)
        if plot_window is None:
            plot_window = self._plot.getOrCreateWindow(window)
            self._windows[window] = plot_window

        series = agxPlot.DataSeries(_Callback(value_fn), key)
        plot_window.add(agxPlot.Curve(self._time_data, series, key))


class _Callback(agxPlot.RealCallbackDataGenerator):
    def __init__(self, value_fn: Callable[[], float]) -> None:
        super().__init__()
        self._value_fn = value_fn

    def get(self) -> float:
        return float(self._value_fn())
